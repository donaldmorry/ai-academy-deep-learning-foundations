# Section 5.5: Hyperparameters and Validation

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.3  
> **Prerequisites:** [Section 5.1](./section-01-learning-algorithms.md); [Section 5.4](./section-04-regularization.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Parameters** are learned from data (weights, biases). **Hyperparameters** are chosen before training — learning rate, batch size, network depth, regularization strength $\lambda$. Goodfellow's Chapter 5.3 explains how **validation sets** and **[cross-validation](../../GLOSSARY.md#cross-validation)** enable hyperparameter selection without contaminating the test set.

The test set is a one-shot final exam. Touch it only once, at the very end.

---

## Parameters vs Hyperparameters

| | Parameters | Hyperparameters |
|---|-----------|-----------------|
| **Examples** | $\mathbf{W}, \mathbf{b}$ | Learning rate, $\lambda$, # layers |
| **Set by** | Gradient descent | Human / search algorithm |
| **Count** | Millions | Dozens |
| **Tuned on** | Training loss | Validation performance |

---

## Train / Validation / Test Split

| Set | Fraction (typical) | Purpose |
|-----|-------------------|---------|
| Training | 60–80% | Update parameters |
| Validation | 10–20% | Select hyperparameters, early stopping |
| Test | 10–20% | Unbiased final estimate |

```python
from sklearn.model_selection import train_test_split

# 60/20/20 split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
# 0.25 of 0.8 = 0.2 overall

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
```

---

## K-Fold Cross-Validation

When data is scarce, partition into $k$ folds. Train on $k-1$, validate on 1, repeat $k$ times, average validation scores.

$$
\text{CV score} = \frac{1}{k}\sum_{i=1}^{k} P(\text{model trained on folds } \neq i, \text{ evaluated on fold } i)
$$
> **Readable form:** Cross-validation score = average validation performance across all $k$ splits.

```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
```

**Cost:** $k$ times training compute. For deep networks, often use single validation split due to cost.

---

## Hyperparameter Search Strategies

| Method | Description | Cost |
|--------|-------------|------|
| **Grid search** | Exhaustive over grid | High |
| **Random search** | Sample random combinations | Medium — often better than grid |
| **Bayesian optimization** | Model $P(\text{score} \mid \text{hyperparams})$ | Efficient for expensive training |
| **Manual tuning** | Expert iteration | Variable |

Goodfellow notes Bergstra & Bengio (2012): **random search** often outperforms grid search in the same budget because important hyperparameters get more diverse values.

```python
import random

search_space = {
    'lr': [1e-4, 3e-4, 1e-3, 3e-3],
    'weight_decay': [0, 1e-5, 1e-4, 1e-3],
    'batch_size': [32, 64, 128],
}

best_val_acc, best_config = 0, None
for trial in range(20):  # random search: 20 trials
    config = {k: random.choice(v) for k, v in search_space.items()}
    val_acc = train_and_validate(config)
    if val_acc > best_val_acc:
        best_val_acc, best_config = val_acc, config
    print(f"Trial {trial}: {config} → val_acc={val_acc:.3f}")
```

---

## What to Tune

Common high-impact hyperparameters:

1. **Learning rate** — most sensitive
2. **Batch size** — interacts with learning rate
3. **Weight decay** ($\lambda$)
4. **Architecture** — depth, width, activation
5. **Dropout rate**
6. **Optimizer** — SGD vs Adam vs others

Tune in order of impact: learning rate first, then regularization, then architecture.

---

## Test Set Hygiene

**Never:**
- Tune hyperparameters on test set
- Peek at test results during development
- Retrain on train+val then report test without noting the retrain

**Correct workflow:**
1. Split train/val/test
2. Tune on val only
3. Retrain best config on train+val
4. Report test performance **once**

Repeated test set use makes it a validation set in disguise — optimistic bias accumulates.

---

## Nested Cross-Validation

For unbiased performance estimation when hyperparameter search is expensive:

- **Outer loop:** $k$-fold estimates generalization
- **Inner loop:** hyperparameter search on outer training folds

Rarely used in deep learning due to compute cost but gold standard for small-data classical ML.

---

## Learning Rate Range Test

Before full hyperparameter search, find a sensible learning rate range by sweeping $\eta$ exponentially and watching loss:

```python
import torch
import torch.nn as nn
import numpy as np

model = nn.Linear(10, 2)
X = torch.randn(64, 10)
y = torch.randint(0, 2, (64,))

lrs = np.logspace(-5, 0, 20)
losses = []

for lr in lrs:
    model = nn.Linear(10, 2)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(10):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(X), y)
        loss.backward()
        opt.step()
    losses.append(loss.item())

best_lr = lrs[np.argmin(losses)]
print(f"Suggested lr range center: {best_lr:.2e}")
```

Loss should decrease smoothly; divergence or plateau at all rates signals architecture or data bugs ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Bayesian Hyperparameter Optimization

**Optuna** and similar libraries model validation score as a function of hyperparameters, sampling promising regions:

```python
# pip install optuna
import optuna
import torch
import torch.nn as nn

def objective(trial):
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    wd = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
    hidden = trial.suggest_categorical('hidden', [32, 64, 128])

    model = nn.Sequential(nn.Linear(20, hidden), nn.ReLU(), nn.Linear(hidden, 2))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    # ... train and return validation accuracy
    return val_accuracy  # maximize

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30)
print(study.best_params)
```

More efficient than random search when each trial costs minutes of GPU time — the surrogate model focuses trials near promising configurations.

---

## Stratified Splits for Imbalanced Data

When classes are imbalanced, random splits may leave rare classes underrepresented in validation:

```python
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

**Stratification** preserves class proportions in each fold — critical when $P$ is F1 or per-class recall ([Section 5.1](./section-01-learning-algorithms.md)).

---

## Common Mistakes

1. **No validation set** — tuning on training error selects overfit models.
2. **Test set peeking** — invalidates final performance claim.
3. **Grid search on too many hyperparameters** — combinatorial explosion.
4. **Not fixing random seeds** during search — noisy comparisons.
5. **Changing preprocessing after seeing test data** — data leakage.

---

## Key Takeaways

1. Hyperparameters are set before training; parameters are learned during.
2. Validation set selects hyperparameters; test set is final evaluation only.
3. Cross-validation gives robust estimates when data is limited.
4. Random search often beats grid search for the same compute budget.
5. Test set hygiene is non-negotiable for credible results.

---

## Reflection Questions

1. Why is tuning on the test set statistically invalid?
2. When is k-fold CV worth the compute cost for deep networks?
3. Why might random search outperform grid search?
4. What is the correct order of operations for train/val/test?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*.
- [GLOSSARY: Cross-Validation](../../GLOSSARY.md#cross-validation)

---

**Next:** [Section 5.6 — Maximum Likelihood Estimation](./section-06-maximum-likelihood-estimation.md)



