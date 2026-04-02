# Lakshminarayanan et al. 2017 — Tier 3 Reproduction

**Paper**: [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474)  
**Authors**: Balaji Lakshminarayanan, Alexander Pritzel, Charles Blundell  
**Venue**: NeurIPS 2017

## What this reproduces

Independent PyTorch reimplementation of the deep ensemble method applied to ResNet20 on CIFAR-10. Reuses trained models from our [Fort et al. 2019 reproduction](https://github.com/uberdavid-bot/fort2019-reproduction) as the vanilla ensemble baseline, then trains adversarial variants with FGSM.

This is the foundational paper that both Fort 2019 and Havasi 2021 (MIMO) build on. Our three reproductions form a complete chain on the same ResNet20/CIFAR-10 setup:

1. **Lakshminarayanan 2017** (this repo): Proposes deep ensembles + adversarial training
2. **Fort 2019** ([repo](https://github.com/uberdavid-bot/fort2019-reproduction)): Explains *why* ensembles work (loss landscape diversity)
3. **Havasi 2021** ([repo](https://github.com/uberdavid-bot/mimo-reproduction)): Achieves ensemble diversity in a single forward pass (MIMO)

### Target claims

1. **Increasing ensemble size improves accuracy, NLL, and Brier score** (Figure 2a)
2. **Adversarial training further improves all metrics** (Figure 2a)
3. **OOD examples have higher predictive entropy** — train on CIFAR-10, OOD on SVHN (Section 3.2)
4. **Ensembles produce well-calibrated uncertainty estimates** (ECE, reliability diagrams)

### Adversarial training (FGSM)

The paper proposes augmenting training with FGSM adversarial examples (Goodfellow et al. 2014):

- Generate perturbation: `x_adv = x + ε * sign(∇_x L(θ, x, y))`
- ε = 0.01 × range of training data per dimension
- Train on both clean and adversarial examples each batch
- This smooths predictive distributions and improves calibration

## Setup

```bash
conda create -n deep-ensembles python=3.10 -y
conda activate deep-ensembles
pip install torch torchvision wandb numpy scikit-learn
```

## Usage

### Reusing Fort 2019 models (fastest — only trains adversarial variants)

```bash
# Point to your Fort reproduction results
python reproduce.py \
    --fort-dir ~/projects/fort2019-reproduction/results \
    --use-wandb
```

This loads the 3 trained vanilla seeds from Fort, trains 3 adversarial seeds fresh (~45 min), and runs all evaluations.

### Full from scratch (~90 min total)

```bash
python reproduce.py --use-wandb
```

### Quick test

```bash
python reproduce.py --seeds 42 --epochs 10
```

## Key implementation details

| Aspect | Paper | This reproduction |
|--------|-------|-------------------|
| Architecture | Not specified (various) | ResNet20 (272K params) |
| Ensemble size | 5 (default) | 3 (matches Fort/MIMO) |
| Optimizer | Adam, LR=0.1 | Adam, LR=1e-3 (Keras schedule) |
| Adversarial | FGSM, ε=0.01×range | FGSM, ε=0.01 |
| OOD dataset | SVHN (for CIFAR-trained) | Same |
| Calibration | ECE, 15 bins | Same |

## Output structure

```
results/
├── vanilla_seed42/
│   └── final.pt
├── vanilla_seed137/
│   └── final.pt
├── vanilla_seed256/
│   └── final.pt
├── adv_seed42/
│   └── final.pt
├── adv_seed137/
│   └── final.pt
├── adv_seed256/
│   └── final.pt
└── reproduction_summary.json
```

## SOTAVerified submission

- **Paper**: Lakshminarayanan et al. 2017 (arXiv:1612.01474)
- **Dataset**: CIFAR-10
- **Metric**: Test accuracy (%) — report ensemble accuracy
- **Tier**: 3 (independent reimplementation)
- **Hardware**: RTX 3090
- **Notes**: Vanilla and adversarial ensembles (M=1,2,3), OOD detection, calibration metrics. Reuses Fort 2019 ResNet20 seeds as vanilla baseline.

## License

MIT
