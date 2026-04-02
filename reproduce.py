#!/usr/bin/env python3
"""
Tier 3 Reproduction: Lakshminarayanan et al. 2017
"Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles"
(arXiv:1612.01474, NeurIPS 2017)

Independent PyTorch reimplementation using ResNet20 on CIFAR-10.
Reuses trained models from our Fort et al. 2019 reproduction as the
"vanilla ensemble" baseline, then trains adversarial-training variants.

Reproduces:
  - Figure 2(a): Effect of ensemble size + adversarial training on
    accuracy, NLL, and Brier score
  - Section 3.2: OOD detection (CIFAR-10 vs SVHN) via predictive entropy
  - Calibration: ECE and reliability diagrams
  - Core claim: ensembles + adversarial training improve uncertainty

Paper setup:
  - Ensemble of M independently trained networks (random init only)
  - Adversarial training: FGSM with epsilon = 0.01 * input range
  - Metrics: Accuracy, NLL, Brier score, ECE, OOD entropy separation

Author: David Colmenares (independent reimplementation)
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
    print("wandb not installed — logging locally only")


# =============================================================================
# ResNet20 (identical to Fort 2019 reproduction)
# =============================================================================

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet20(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, 16, 3, stride=1)
        self.layer2 = self._make_layer(16, 32, 3, stride=2)
        self.layer3 = self._make_layer(32, 64, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_ch, out_ch, n, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, n):
            layers.append(BasicBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        return self.fc(out)


# =============================================================================
# LR schedule (same as Fort reproduction)
# =============================================================================

def lr_schedule(epoch):
    lr = 1e-3
    if epoch >= 180:
        lr *= 1e-4
    elif epoch >= 160:
        lr *= 1e-3
    elif epoch >= 120:
        lr *= 1e-2
    elif epoch >= 80:
        lr *= 1e-1
    return lr


# =============================================================================
# Adversarial training (FGSM — Section 2 of the paper)
# =============================================================================

def fgsm_attack(model, inputs, targets, epsilon):
    """Fast Gradient Sign Method perturbation.

    Paper: epsilon = 0.01 * range of training data per dimension.
    For normalized CIFAR-10 (mean-subtracted, range ~[-0.5, 0.5]):
      epsilon ≈ 0.01 * 1.0 = 0.01

    Returns perturbed inputs.
    """
    inputs.requires_grad_(True)
    outputs = model(inputs)
    loss = F.cross_entropy(outputs, targets)
    loss.backward()

    # FGSM: perturb in direction of gradient sign
    perturbation = epsilon * inputs.grad.sign()
    adv_inputs = inputs + perturbation
    inputs.requires_grad_(False)

    return adv_inputs.detach()


def train_one_epoch(model, loader, optimizer, device, epsilon=0.0):
    """Train one epoch, optionally with adversarial training."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        if epsilon > 0:
            # Generate adversarial examples
            adv_inputs = fgsm_attack(model, inputs.clone(), targets, epsilon)
            # Train on both clean and adversarial (paper concatenates them)
            all_inputs = torch.cat([inputs, adv_inputs], dim=0)
            all_targets = torch.cat([targets, targets], dim=0)
        else:
            all_inputs = inputs
            all_targets = targets

        optimizer.zero_grad()
        outputs = model(all_inputs)
        loss = F.cross_entropy(outputs, all_targets)
        loss.backward()
        optimizer.step()

        # Track metrics on clean data only
        with torch.no_grad():
            clean_out = model(inputs)
            total_loss += F.cross_entropy(clean_out, targets).item() * inputs.size(0)
            _, predicted = clean_out.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

    return total_loss / total, 100.0 * correct / total


# =============================================================================
# Data
# =============================================================================

def get_cifar10_loaders(batch_size=128, data_dir='./data', num_workers=4):
    mean = [0.4914, 0.4822, 0.4465]
    std = [1.0, 1.0, 1.0]

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


def get_svhn_loader(batch_size=128, data_dir='./data', num_workers=4):
    """SVHN test set for OOD detection (paper Section 3.2)."""
    mean = [0.4914, 0.4822, 0.4465]  # Use CIFAR normalization
    std = [1.0, 1.0, 1.0]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    svhn = torchvision.datasets.SVHN(
        root=data_dir, split='test', download=True, transform=transform)
    return DataLoader(svhn, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


# =============================================================================
# Ensemble evaluation
# =============================================================================

@torch.no_grad()
def get_model_predictions(model, loader, device):
    """Get softmax predictions for a single model."""
    model.eval()
    all_probs = []
    all_targets = []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        probs = F.softmax(outputs, dim=1)
        all_probs.append(probs.cpu())
        all_targets.append(targets)
    return torch.cat(all_probs, 0), torch.cat(all_targets, 0)


def ensemble_evaluate(models, loader, device):
    """Evaluate an ensemble of models.

    Returns metrics matching Figure 2(a) of the paper:
      - Accuracy, NLL, Brier score, ECE
    Also returns raw predictions for OOD analysis.
    """
    # Collect predictions from each member
    all_member_probs = []
    targets = None
    for model in models:
        probs, tgts = get_model_predictions(model, loader, device)
        all_member_probs.append(probs)
        targets = tgts

    member_probs = torch.stack(all_member_probs, dim=0)  # (M, N, C)
    M = len(models)

    # Ensemble: average softmax probabilities
    ensemble_probs = member_probs.mean(dim=0)  # (N, C)

    # Accuracy
    preds = ensemble_probs.argmax(dim=1)
    accuracy = (preds == targets).float().mean().item() * 100

    # NLL (negative log-likelihood)
    nll = F.nll_loss(torch.log(ensemble_probs + 1e-8), targets).item()

    # Brier score: mean squared error between predicted probs and one-hot
    one_hot = F.one_hot(targets, num_classes=ensemble_probs.shape[1]).float()
    brier = ((ensemble_probs - one_hot) ** 2).sum(dim=1).mean().item()

    # ECE
    ece = compute_ece(ensemble_probs, targets)

    # Per-member accuracies
    member_accs = []
    for m in range(M):
        m_preds = member_probs[m].argmax(dim=1)
        m_acc = (m_preds == targets).float().mean().item() * 100
        member_accs.append(m_acc)

    # Predictive entropy (for OOD detection)
    entropy = -(ensemble_probs * torch.log(ensemble_probs + 1e-8)).sum(dim=1)

    return {
        'accuracy': accuracy,
        'nll': nll,
        'brier': brier,
        'ece': ece,
        'member_accs': member_accs,
        'mean_member_acc': np.mean(member_accs),
        'entropy': entropy,
        'ensemble_probs': ensemble_probs,
    }


def compute_ece(probs, targets, n_bins=15):
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(targets)
    ece = 0.0
    for bl, bu in zip(np.linspace(0, 1, n_bins + 1)[:-1],
                      np.linspace(0, 1, n_bins + 1)[1:]):
        in_bin = (confidences > bl) & (confidences <= bu)
        prop = in_bin.float().mean()
        if prop > 0:
            ece += (confidences[in_bin].mean() -
                    accuracies[in_bin].float().mean()).abs() * prop
    return ece.item()


def compute_ood_metrics(in_entropy, ood_entropy):
    """OOD detection metrics using predictive entropy.

    Paper Section 3.2: Train on CIFAR-10, evaluate entropy on
    CIFAR-10 (in-distribution) vs SVHN (out-of-distribution).
    OOD examples should have higher entropy (more uniform predictions).

    Returns AUROC and mean entropy statistics.
    """
    from sklearn.metrics import roc_auc_score

    # Labels: 0 = in-distribution, 1 = OOD
    labels = np.concatenate([
        np.zeros(len(in_entropy)),
        np.ones(len(ood_entropy)),
    ])
    scores = np.concatenate([
        in_entropy.numpy(),
        ood_entropy.numpy(),
    ])

    auroc = roc_auc_score(labels, scores)

    return {
        'auroc': auroc,
        'in_dist_entropy_mean': in_entropy.mean().item(),
        'in_dist_entropy_std': in_entropy.std().item(),
        'ood_entropy_mean': ood_entropy.mean().item(),
        'ood_entropy_std': ood_entropy.std().item(),
    }


# =============================================================================
# Training a single seed
# =============================================================================

def train_single_model(seed, args, device, adversarial=False):
    """Train one ResNet20 with optional adversarial training."""
    variant = 'adv' if adversarial else 'vanilla'
    save_dir = Path(args.output_dir) / f'{variant}_seed{seed}'
    save_dir.mkdir(parents=True, exist_ok=True)

    # Check if done
    if (save_dir / 'final.pt').exists():
        print(f"  {variant} seed {seed}: already trained, loading...")
        model = ResNet20().to(device)
        ckpt = torch.load(save_dir / 'final.pt', weights_only=False,
                          map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        return model, ckpt.get('best_acc', 0)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model = ResNet20().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size, data_dir=args.data_dir,
        num_workers=args.num_workers)

    epsilon = 0.01 if adversarial else 0.0

    run = None
    if HAS_WANDB and args.use_wandb:
        run = wandb.init(
            project=args.wandb_project,
            name=f'resnet20_{variant}_seed{seed}',
            config={
                'seed': seed, 'adversarial': adversarial,
                'epsilon': epsilon, 'epochs': args.epochs,
                'paper': 'Lakshminarayanan et al. 2017 (arXiv:1612.01474)',
                'reproduction_tier': 3,
            },
            reinit=True,
        )

    print(f"\n  Training {variant} seed {seed} "
          f"({'ε='+str(epsilon) if adversarial else 'no AT'})...")

    best_acc = 0.0
    for epoch in range(args.epochs):
        current_lr = lr_schedule(epoch)
        for pg in optimizer.param_groups:
            pg['lr'] = current_lr

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, epsilon=epsilon)

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                model.eval()
                test_loss, test_correct, test_total = 0, 0, 0
                for inputs, targets in test_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    test_loss += F.cross_entropy(outputs, targets).item() * inputs.size(0)
                    _, predicted = outputs.max(1)
                    test_correct += predicted.eq(targets).sum().item()
                    test_total += targets.size(0)

                test_acc = 100.0 * test_correct / test_total
                best_acc = max(best_acc, test_acc)

                if run:
                    wandb.log({'epoch': epoch, 'test_acc': test_acc,
                               'train_loss': train_loss, 'lr': current_lr})

                if epoch % 50 == 0 or epoch == args.epochs - 1:
                    print(f"    Epoch {epoch:3d} | Test {test_acc:.2f}% | "
                          f"Best {best_acc:.2f}%")

        # Checkpoint every 20 epochs
        if epoch % 20 == 0 and epoch > 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, save_dir / 'checkpoint.pt')

    torch.save({
        'model_state_dict': model.state_dict(),
        'best_acc': best_acc,
        'seed': seed,
        'adversarial': adversarial,
    }, save_dir / 'final.pt')

    # Clean checkpoint
    if (save_dir / 'checkpoint.pt').exists():
        (save_dir / 'checkpoint.pt').unlink()

    if run:
        wandb.finish()

    print(f"    Done: {variant} seed {seed} = {best_acc:.2f}%")
    return model, best_acc


def load_fort_model(fort_dir, seed, device):
    """Load a pre-trained model from the Fort 2019 reproduction."""
    ckpt_path = Path(fort_dir) / f'seed_{seed}' / 'final.pt'
    if not ckpt_path.exists():
        return None
    model = ResNet20().to(device)
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    return model


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Lakshminarayanan 2017 Tier 3 Reproduction')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 137, 256],
                        help='Seeds for ensemble members')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--output-dir', type=str, default='./results')
    parser.add_argument('--fort-dir', type=str, default=None,
                        help='Path to Fort 2019 results/ dir to reuse models')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--use-wandb', action='store_true')
    parser.add_argument('--wandb-project', type=str,
                        default='lakshminarayanan2017-reproduction')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    _, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size, data_dir=args.data_dir,
        num_workers=args.num_workers)

    # =========================================================================
    # Phase 1: Gather vanilla ensemble (reuse Fort models or train fresh)
    # =========================================================================
    print(f"\n{'='*60}")
    print("PHASE 1: Vanilla ensemble (no adversarial training)")
    print(f"{'='*60}")

    vanilla_models = []
    for seed in args.seeds:
        # Try loading from Fort reproduction
        if args.fort_dir:
            model = load_fort_model(args.fort_dir, seed, device)
            if model is not None:
                print(f"  Loaded Fort seed {seed}")
                vanilla_models.append(model)
                continue

        # Otherwise train fresh
        model, _ = train_single_model(seed, args, device, adversarial=False)
        vanilla_models.append(model)

    # =========================================================================
    # Phase 2: Train adversarial ensemble
    # =========================================================================
    print(f"\n{'='*60}")
    print("PHASE 2: Adversarial ensemble (FGSM ε=0.01)")
    print(f"{'='*60}")

    adv_models = []
    for seed in args.seeds:
        model, _ = train_single_model(seed, args, device, adversarial=True)
        adv_models.append(model)

    # =========================================================================
    # Phase 3: Evaluate ensembles (Figure 2a)
    # =========================================================================
    print(f"\n{'='*60}")
    print("PHASE 3: Ensemble evaluation")
    print(f"{'='*60}")

    results = {}

    # Evaluate for increasing ensemble sizes: M=1, 2, 3
    for variant_name, models in [('Vanilla', vanilla_models),
                                  ('Adversarial', adv_models)]:
        for M in range(1, len(models) + 1):
            subset = models[:M]
            metrics = ensemble_evaluate(subset, test_loader, device)
            key = f'{variant_name} M={M}'
            results[key] = {
                'accuracy': metrics['accuracy'],
                'nll': metrics['nll'],
                'brier': metrics['brier'],
                'ece': metrics['ece'],
                'mean_member_acc': metrics['mean_member_acc'],
                'member_accs': metrics['member_accs'],
                'entropy': metrics['entropy'],
            }
            print(f"  {key:20s} | Acc {metrics['accuracy']:.2f}% | "
                  f"NLL {metrics['nll']:.4f} | Brier {metrics['brier']:.4f} | "
                  f"ECE {metrics['ece']:.4f}")

    # =========================================================================
    # Phase 4: OOD detection (Section 3.2)
    # =========================================================================
    print(f"\n{'='*60}")
    print("PHASE 4: OOD detection (CIFAR-10 vs SVHN)")
    print(f"{'='*60}")

    try:
        svhn_loader = get_svhn_loader(
            batch_size=args.batch_size, data_dir=args.data_dir,
            num_workers=args.num_workers)

        ood_results = {}
        for variant_name, models in [('Vanilla', vanilla_models),
                                      ('Adversarial', adv_models)]:
            # Full ensemble
            in_metrics = ensemble_evaluate(models, test_loader, device)
            ood_metrics = ensemble_evaluate(models, svhn_loader, device)

            ood_eval = compute_ood_metrics(
                in_metrics['entropy'], ood_metrics['entropy'])
            ood_results[variant_name] = ood_eval

            print(f"  {variant_name} ensemble (M={len(models)}):")
            print(f"    In-dist entropy:  {ood_eval['in_dist_entropy_mean']:.4f}"
                  f" ± {ood_eval['in_dist_entropy_std']:.4f}")
            print(f"    OOD entropy:      {ood_eval['ood_entropy_mean']:.4f}"
                  f" ± {ood_eval['ood_entropy_std']:.4f}")
            print(f"    AUROC:            {ood_eval['auroc']:.4f}")

    except Exception as e:
        print(f"  SVHN download failed: {e}")
        print("  Skipping OOD detection.")
        ood_results = {}

    # =========================================================================
    # Phase 5: Summary
    # =========================================================================
    print(f"\n{'='*70}")
    print("REPRODUCTION SUMMARY — Figure 2(a) (Lakshminarayanan et al. 2017)")
    print(f"{'='*70}")
    print(f"{'Method':<22} | {'Acc (%)':>8} | {'NLL':>8} | {'Brier':>8} | "
          f"{'ECE':>8}")
    print('-' * 70)

    for key in sorted(results.keys()):
        r = results[key]
        print(f"{key:<22} | {r['accuracy']:8.2f} | {r['nll']:8.4f} | "
              f"{r['brier']:8.4f} | {r['ece']:8.4f}")

    print(f"\nPaper claims:")
    print(f"  1. Increasing ensemble size improves accuracy, NLL, and Brier")
    print(f"  2. Adversarial training further improves all metrics")
    print(f"  3. OOD examples (SVHN) have higher entropy than in-dist (CIFAR-10)")

    # Save
    # Convert tensors for JSON serialization
    json_results = {}
    for k, v in results.items():
        json_results[k] = {
            'accuracy': v['accuracy'],
            'nll': v['nll'],
            'brier': v['brier'],
            'ece': v['ece'],
            'mean_member_acc': v['mean_member_acc'],
            'member_accs': v['member_accs'],
        }

    summary = {
        'paper': 'Lakshminarayanan et al. 2017 - Simple and Scalable '
                 'Predictive Uncertainty Estimation using Deep Ensembles',
        'arxiv': '1612.01474',
        'venue': 'NeurIPS 2017',
        'reproduction_tier': 3,
        'architecture': 'ResNet20',
        'dataset': 'CIFAR-10',
        'ood_dataset': 'SVHN',
        'framework': 'PyTorch',
        'ensemble_results': json_results,
        'ood_results': ood_results,
        'hyperparameters': {
            'optimizer': 'Adam',
            'initial_lr': 1e-3,
            'lr_schedule': 'step decay at [80, 120, 160, 180]',
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'adversarial_epsilon': 0.01,
            'adversarial_method': 'FGSM',
        },
        'fort2019_models_reused': args.fort_dir is not None,
    }

    with open(Path(args.output_dir) / 'reproduction_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll results saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()
