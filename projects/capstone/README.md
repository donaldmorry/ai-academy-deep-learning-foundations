# Capstone Project: Deep Learning Research Reproduction

> **Course:** 3 — Deep Learning  
> **When:** After completing Chapters 01–20  
> **Estimated time:** 25–45 hours

---

## Project Overview

Demonstrate mastery of Course 3 by reproducing and extending a deep-learning result. The goal is not leaderboard performance; it is disciplined reasoning about data, architecture, optimization, regularization, and evaluation.

---

## Requirements

### 1. Project Choice

Choose one track:

- **Optimization study:** compare SGD, Adam, schedules, and initialization on a controlled task
- **Architecture study:** CNN, RNN/attention, autoencoder, or probabilistic model variant
- **Generative study:** VAE, RBM, GAN-style baseline, or diffusion precursor
- **Representation study:** transfer learning, embeddings, or disentanglement probe
- **Paper reproduction:** reproduce a compact result from a peer-reviewed paper

### 2. Technical Requirements

| Component | Requirement |
|-----------|-------------|
| Theory map | Identify objective, assumptions, and key equations |
| Baseline | Simple model or published baseline |
| Implementation | Reproducible training script or notebook |
| Optimization diagnostics | Loss curves, gradient/activation checks, seed sensitivity |
| Regularization | At least one explicit regularization or capacity-control experiment |
| Evaluation | Held-out metrics plus qualitative/error analysis where relevant |
| Extension | One ablation, variant, or new dataset/domain test |

### 3. Deliverables

```text
capstone/
├── README.md              # Research question, setup, headline result
├── report.md              # Theory, experiments, ablations, limitations
├── notebooks/             # Exploratory runs and visualizations
├── src/                   # Reusable model/training/evaluation code
├── configs/               # Hyperparameters and seeds
├── results/               # Tables, plots, generated samples
└── requirements.txt
```

---

## Evaluation Rubric

| Criterion | Weight | Excellent |
|-----------|--------|-----------|
| Theoretical grounding | 20% | Objective and assumptions are correct and connected to Goodfellow |
| Implementation quality | 20% | Reproducible, modular, and tested on a toy case |
| Experimental design | 20% | Baselines, ablations, and seed controls are meaningful |
| Diagnostics | 15% | Training path is inspected, not merely reported |
| Evaluation | 15% | Metrics and qualitative analysis support the conclusion |
| Documentation | 10% | Clear enough for another learner to rerun and critique |

---

## Milestone: DL Engineer

Completing this capstone plus Course 3 chapters earns the **DL Engineer** milestone and prepares you for Course 4 generative systems.
