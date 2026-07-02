# Section 5.10: Building Machine Learning Algorithms

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.10  
> **Prerequisites:** [Sections 5.1–5.9](./section-01-learning-algorithms.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Goodfellow Chapter 5.10 distills a **recipe** for constructing ML systems: specify the task, choose a performance measure, assemble experience (data), select a model family, define a loss from probabilistic assumptions, optimize with [gradient descent](../../GLOSSARY.md#gradient-descent), and validate. This design pattern unifies linear regression, logistic regression, and deep networks — differing only in model complexity and feature representation.

---

## The ML Algorithm Recipe

```
1. Define task T and performance measure P
2. Collect and preprocess experience E (data)
3. Choose model family F (hypothesis class)
4. Specify loss L from distributional assumption (usually MLE)
5. Add regularization (MAP / explicit penalty)
6. Optimize parameters with SGD or variant
7. Tune hyperparameters on validation set
8. Evaluate once on test set
```

Every step has a principled answer from earlier sections in this chapter.

---

## Example: Spam Classifier End-to-End

| Step | Spam example |
|------|-------------|
| Task $T$ | Binary classification: spam vs ham |
| Performance $P$ | F1 score (imbalanced classes) |
| Experience $E$ | Labeled email corpus |
| Model $\mathcal{F}$ | Logistic regression → later, LSTM/Transformer |
| Loss $L$ | Binary cross-entropy (Bernoulli MLE) |
| Regularization | L2 weight decay |
| Optimizer | Adam, mini-batch 64 |
| Validation | 80/10/10 split, tune $\lambda$ and lr |

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

class SpamClassifier(nn.Chapter):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128)
        self.fc = nn.Linear(128, 1)

    def forward(self, token_ids):
        # Simple: mean pool embeddings
        emb = self.embedding(token_ids).mean(dim=1)
        return self.fc(emb).squeeze(-1)

model = SpamClassifier(vocab_size=10000)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.BCEWithLogitsLoss()

# Training loop follows recipe step 6
```

---

## Feature Pipelines vs End-to-End

**Traditional ML:**
```
Raw data → hand features → simple model → prediction
```

**Deep learning:**
```
Raw data → learned features (layers 1..L-1) → output layer → prediction
```

Goodfellow's "end-to-end" principle: minimize hand-engineering; let gradients shape representations ([representation learning](../../GLOSSARY.md#representation-learning)). When data is abundant, end-to-end wins. With scarce data, hand features or pretraining help.

---

## Debugging Checklist

When a model underperforms, diagnose systematically ([Chapter 11](../chapter-11-practical-methodology/README.md)):

1. **Can it overfit a single batch?** If no → bug in code/graph.
2. **Is training loss decreasing?** If no → lr, initialization, or architecture issue.
3. **Train-val gap large?** → overfitting: regularize, more data, less capacity.
4. **Both errors high?** → underfitting: more capacity, train longer.
5. **NaN in loss?** → numerical issues ([Chapter 04](../chapter-04-numerical-computation/README.md)).

```python
# Step 1: single-batch overfit test
tiny_loader = DataLoader(train_set, batch_size=8, shuffle=False)
for epoch in range(200):
    loss = train_one_batch(model, next(iter(tiny_loader)))
assert loss < 0.01, "Model cannot memorize 8 examples — debug!"
```

---

## Software Architecture Patterns

Production ML systems separate:

| Component | Responsibility |
|-----------|---------------|
| Data pipeline | Load, augment, batch |
| Model | `forward()` definition |
| Loss / metrics | Training objective vs evaluation |
| Optimizer | Parameter updates |
| Trainer | Loop orchestration |
| Checkpointing | Save/resume weights |

PyTorch `nn.Chapter` + `DataLoader` + training loop is the minimal pattern ([Section 6.8](../chapter-06-deep-feedforward-networks/section-08-implementation-from-scratch.md)).

---

## Challenges Motivating Deep Learning

Goodfellow Section 5.11 previews why depth helps:

1. **Curse of dimensionality** — shallow models need exponentially many units; deep compositions are efficient
2. **Manifold hypothesis** — data lies on low-dimensional structure; deep nets unfold manifolds
3. **Distributed representations** — exponential concepts with linear parameters
4. **Compositionality** — features compose hierarchically (edges → shapes → objects)

These motivate [Chapter 06](../chapter-06-deep-feedforward-networks/README.md) and beyond.

---

## Always Establish a Baseline

Before building complex models, train simple baselines on the same data split:

| Baseline | Purpose |
|----------|---------|
| Majority class | Lower bound for classification |
| Logistic regression | Linear separability check |
| Mean predictor | Lower bound for regression |
| Previous production model | Improvement threshold |

```python
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score

dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train, y_train)
baseline_f1 = f1_score(y_val, dummy.predict(X_val))
print(f"Majority-class F1: {baseline_f1:.3f}")
# Your model must beat this to justify complexity
```

A deep network that barely beats majority class is not production-ready — the recipe demands honest comparison at step 2.

---

## Experiment Tracking and Reproducibility

Log hyperparameters, metrics, and code version for every training run:

```python
import json
from datetime import datetime

def log_experiment(config, metrics, path='experiments.jsonl'):
    record = {
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'metrics': metrics,
    }
    with open(path, 'a') as f:
        f.write(json.dumps(record) + '\n')

log_experiment(
    config={'lr': 1e-3, 'weight_decay': 1e-4, 'arch': 'SpamClassifier'},
    metrics={'val_f1': 0.92, 'test_f1': 0.89}
)
```

Tools like Weights & Biases or MLflow extend this pattern — essential when iterating on step 7 (hyperparameter tuning) across dozens of trials.

---

## Data Versioning and Pipeline Hygiene

The recipe fails silently when data changes between experiments:

1. **Version datasets** — hash or timestamp training snapshots
2. **Fit preprocessing on train only** — scalers, vocabulary, normalization stats
3. **Separate train/val/test pipelines** — no augmentation leakage into validation metrics

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train
X_val_scaled = scaler.transform(X_val)           # apply same stats
X_test_scaled = scaler.transform(X_test)
```

Violating step 2 inflates validation $P$ and invalidates the entire recipe.

---

## Common Mistakes

1. **Skipping problem formulation** — building before defining $T$ and $P$.
2. **No baseline** — always compare to logistic regression or majority class.
3. **Leaking test information** through preprocessing or feature selection.
4. **Monolithic scripts** — impossible to test components independently.
5. **Ignoring data quality** — garbage in, garbage out regardless of model.

---

## Key Takeaways

1. ML algorithm = task + measure + data + model + loss + optimizer + validation.
2. Loss functions derive from MLE; regularization from MAP.
3. End-to-end deep learning replaces hand-crafted feature pipelines.
4. Systematic debugging: overfit test → learning curves → regularization.
5. Modular code (data, model, train, eval) scales to production.

---

## Reflection Questions

1. Walk through the recipe for MNIST digit classification.
2. When would you prefer hand-crafted features over end-to-end learning?
3. What does the single-batch overfit test diagnose?
4. How does Section 5.11 motivate deeper networks?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 5.10–5.11. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 11 — Practical Methodology](../chapter-11-practical-methodology/README.md)
- [Lab 05](./section-lab-05-machine-learning-basics.md)

---

**Next:** [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)
