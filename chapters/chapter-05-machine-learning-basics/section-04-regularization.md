# Section 5.4: Regularization

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.2 (regularization themes); Chapter 7 preview  
> **Prerequisites:** [Section 5.3](./section-03-estimation-bias-and-variance.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**[Regularization](../../GLOSSARY.md#regularization)** modifies the learning algorithm to reduce generalization error — not training error. It encodes prior beliefs that simpler, smoother, or smaller-norm solutions are preferable. Goodfellow distinguishes **explicit regularization** (added penalty terms) from **implicit regularization** (SGD dynamics, architecture choices).

Without regularization, high-capacity models [overfit](./section-02-capacity-and-overfitting.md). Regularization navigates the [bias-variance tradeoff](./section-03-estimation-bias-and-variance.md) deliberately.

---

## Explicit Regularization: Weight Decay (L2)

Add penalty $\frac{\lambda}{2}\|\mathbf{w}\|^2$ to the loss:

$$
L_{\text{total}} = L_{\text{data}} + \frac{\lambda}{2}\sum_i w_i^2
$$
> **Readable form:** Total loss = data fit error plus scaled sum of squared weights.

**Effect:** shrinks weights toward zero; smoother decision boundaries. Equivalent to MAP with Gaussian prior ([Section 5.7](./section-07-bayesian-statistics.md)).

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4)
# weight_decay = L2 regularization in PyTorch SGD/Adam
```

---

## L1 Regularization

Penalty $\lambda \sum_i |w_i|$ encourages **sparsity** — many weights exactly zero. Corresponds to Laplace prior ([Section 3.3](../chapter-03-probability-information-theory/section-03-common-distributions.md)).

Useful for feature selection and interpretable models; less common than L2 in deep networks.

---

## Early Stopping

Stop training when validation error stops improving. Equivalent to limiting optimization trajectory — prevents wandering into high-variance regions of parameter space.

```python
best_val_loss = float('inf')
patience, counter = 10, 0
best_weights = None

for epoch in range(max_epochs):
    val_loss = validate(model, val_loader)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            model.load_state_dict(best_weights)
            break
```

Keras `EarlyStopping` callback automates this ([Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-09-neural-networks/section-08-callbacks-training-control-and-model-persistence.md)).

---

## Dropout

Randomly zero activations during training ([dropout](../../GLOSSARY.md#dropout)). Forces redundant representations; approximates model averaging. Disabled at inference.

See [Chapter 07](../chapter-07-regularization/README.md) for full treatment.

---

## Data Augmentation

Label-preserving transforms expand effective training set ([Section 7.3](../chapter-07-regularization/section-03-dataset-augmentation.md)). Regularizes by preventing memorization of exact pixel patterns.

---

## Implicit Regularization

Not added to the loss, but affects generalization:

| Mechanism | Effect |
|-----------|--------|
| [SGD](./section-09-stochastic-gradient-descent.md) noise | Escapes sharp minima |
| Small batch size | More gradient noise |
| Batch normalization | Implicit regularization via batch stats |
| Architecture (conv, weight sharing) | Strong inductive bias |
| Label smoothing | Prevents overconfident predictions |

---

## Choosing Regularization Strength

$\lambda$ too small: overfitting. Too large: underfitting (weights crushed to zero).

Tune $\lambda$ on **validation set** via grid search or random search ([Section 5.5](./section-05-hyperparameters-and-validation.md)).

```python
import numpy as np

lambdas = [0, 1e-5, 1e-4, 1e-3, 1e-2]
val_errors = []

for lam in lambdas:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=lam)
    # train model...
    val_errors.append(validate(model, val_loader))

best_lam = lambdas[np.argmin(val_errors)]
print(f"Best weight_decay: {best_lam}")
```

---

## Regularization vs More Data

Both reduce overfitting, but differently:

- **More data** reduces variance without increasing bias
- **Regularization** increases bias slightly to reduce variance more

When data is cheap, collect more. When data is scarce, regularize aggressively.

---

## Label Smoothing

Instead of hard one-hot targets, distribute a small mass $\alpha$ uniformly:

$$
\tilde{y}_i = (1 - \alpha)\, y_i + \frac{\alpha}{k}
$$
> **Readable form:** Smoothed label = mostly true class plus small uniform probability on all classes.

Prevents the model from pushing logits to extreme values — acts as [regularization](../../GLOSSARY.md#regularization) on the output layer:

```python
import torch
import torch.nn.functional as F

logits = torch.randn(4, 10)
hard_targets = torch.tensor([3, 1, 7, 0])
smooth_targets = F.one_hot(hard_targets, 10).float()
smooth_targets = smooth_targets * 0.9 + 0.01  # alpha=0.1 for 10 classes

loss_hard = F.cross_entropy(logits, hard_targets)
loss_smooth = -(smooth_targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
```

PyTorch `CrossEntropyLoss(label_smoothing=0.1)` applies this automatically.

---

## Elastic Net: Combining L1 and L2

When you want both shrinkage and sparsity:

$$
L_{\text{total}} = L_{\text{data}} + \lambda_1 \|\mathbf{w}\|_1 + \lambda_2 \|\mathbf{w}\|_2^2
$$
> **Readable form:** Total loss = data error plus L1 sparsity penalty plus L2 shrinkage penalty.

Useful for high-dimensional tabular features where many inputs are irrelevant. In deep networks, pure L2 (weight decay) dominates; L1 appears mainly in linear baselines and interpretability-focused models.

---

## Worked Example: Comparing Regularization Strengths

Train the same MLP with different `weight_decay` values and plot validation curves:

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

X = torch.randn(500, 20)
y = (X[:, :3].sum(dim=1) > 0).long()
loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

def train_with_wd(wd, epochs=50):
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=wd)
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            nn.CrossEntropyLoss()(model(xb), yb).backward()
            opt.step()
    return (model(X).argmax(1) == y).float().mean().item()

for wd in [0, 1e-4, 1e-2, 1e-1]:
    print(f"weight_decay={wd:.0e} → train acc={train_with_wd(wd):.2%}")
```

Too much regularization drives accuracy toward chance — the sweet spot minimizes validation error, not training error.

---

## Common Mistakes

1. **Regularizing bias terms** — usually only weight matrices, not biases.
2. **Applying dropout at test time** — destroys predictions.
3. **Tuning $\lambda$ on test set** — use validation.
4. **Confusing weight decay with learning rate** — both shrink weights but differently.
5. **Over-regularizing small datasets** — model cannot learn signal.

---

## Key Takeaways

1. Regularization targets generalization error, not training error.
2. L2 weight decay = Gaussian prior; L1 = Laplace prior (sparsity).
3. Early stopping, dropout, and augmentation are powerful regularizers.
4. SGD and architecture provide implicit regularization.
5. Tune regularization strength on validation data.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 5.2, 7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 07 — Regularization](../chapter-07-regularization/README.md)

---

**Next:** [Section 5.5 — Hyperparameters and Validation](./section-05-hyperparameters-and-validation.md)



