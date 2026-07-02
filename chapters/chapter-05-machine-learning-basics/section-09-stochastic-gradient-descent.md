# Section 5.9: Stochastic Gradient Descent

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.9  
> **Prerequisites:** [Section 4.3](../chapter-04-numerical-computation/section-03-gradient-based-optimization.md); [Section 5.1](./section-01-learning-algorithms.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**[Stochastic gradient descent (SGD)](../../GLOSSARY.md#stochastic-gradient-descent)** estimates the full-data gradient using a **mini-batch** of $b$ examples, enabling training on datasets too large to fit in memory or process per update. Goodfellow Chapter 5.9 explains the noise-variance tradeoff, convergence behavior, and why SGD's stochasticity acts as implicit [regularization](./section-04-regularization.md) that helps generalization.

---

## Batch vs Stochastic vs Mini-Batch

| Variant | Gradient estimate | Noise | Cost per step |
|---------|------------------|-------|---------------|
| **Batch GD** | Full dataset ($m$ examples) | None | $\mathcal{O}(m)$ |
| **SGD** ($b=1$) | Single example | High | $\mathcal{O}(1)$ |
| **Mini-batch** ($b$ examples) | $b$ examples | Medium | $\mathcal{O}(b)$ |

**Mini-batch SGD** is the practical default — $b \in \{32, 64, 128, 256\}$ balances noise and hardware parallelism (GPUs excel at matrix ops on batches).

$$
\mathbf{g}_t = \frac{1}{b}\sum_{i \in \mathcal{B}_t} \nabla_{\boldsymbol{\theta}} L(f(\mathbf{x}^{(i)}; \boldsymbol{\theta}), y^{(i)})
$$

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta_t\, \mathbf{g}_t
$$
> **Readable form:** Update = current parameters − learning rate × average gradient on mini-batch.

---

## Variance of Gradient Estimates

From [Section 3.5](../chapter-03-probability-information-theory/section-05-expectation-and-variance.md): gradient estimate variance scales as $1/b$:

$$
\mathrm{Var}(\hat{\mathbf{g}}) = \frac{1}{b}\mathrm{Var}(\mathbf{g}_{\text{single}})
$$
> **Readable form:** Larger batches → lower-variance gradient estimates → stabler updates.

**Tradeoff:** large $b$ needs more memory and may generalize worse (sharper minima); small $b$ is noisier but may escape poor local minima.

---

## SGD as Implicit Regularization

Noise in SGD prevents settling into sharp minima that generalize poorly. Empirical observation: models trained with small batches often achieve better test error than large-batch training at the same number of epochs.

**Sharp vs flat minima:** flat regions of loss landscape generalize better; SGD noise pushes toward flatter basins.

---

## Learning Rate Schedules

Constant $\eta$ rarely optimal. Common schedules:

| Schedule | Formula / behavior |
|----------|-------------------|
| Step decay | $\eta \leftarrow \eta \times \gamma$ every $k$ epochs |
| Exponential | $\eta_t = \eta_0 e^{-\lambda t}$ |
| Cosine annealing | $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T))$ |
| Warmup | Linear increase for first $w$ steps |
| Reduce on plateau | Decrease when val loss stalls |

```python
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
scheduler = CosineAnnealingLR(optimizer, T_max=100)

for epoch in range(100):
    train_one_epoch(model, train_loader, optimizer)
    scheduler.step()
```

---

## Momentum

Exponential moving average of gradients:

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \mathbf{g}_t, \quad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{v}_{t+1}
$$
> **Readable form:** Velocity = decay × old velocity + new gradient; update along velocity.

Accelerates in consistent directions, dampens oscillations in ravines ([Section 4.2](../chapter-04-numerical-computation/section-02-ill-conditioning.md)).

---

## Full Training Loop

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

dataset = TensorDataset(X_train, y_train)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

model = torch.nn.Linear(784, 10)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(10):
    epoch_loss = 0.0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(batch_x)
    print(f"Epoch {epoch}: avg loss = {epoch_loss/len(dataset):.4f}")
```

---

## Epochs and Data Shuffling

**Shuffle** training data each epoch so consecutive mini-batches are not correlated. `DataLoader(shuffle=True)` handles this.

One **epoch** = one pass through all mini-batches covering the full training set.

---

## Convergence

SGD does not converge to exact minimum — oscillates in a neighborhood. Decreasing $\eta_t$ (annealing) can achieve convergence:

$$
\sum_t \eta_t = \infty, \quad \sum_t \eta_t^2 < \infty
$$
> **Readable form:** Learning rate must decrease slowly enough (Robbins-Monro conditions).

In practice, step decay or cosine annealing suffices.

---

## Common Mistakes

1. **Forgetting `optimizer.zero_grad()`** — gradients accumulate across batches.
2. **Not shuffling data** — biased mini-batch sequences.
3. **Same learning rate for all problems** — always tune $\eta$.
4. **Batch size 1 on GPU** — wastes parallel compute.
5. **Evaluating with `model.train()` mode** — dropout/batchnorm behave incorrectly.

---

## Key Takeaways

1. Mini-batch SGD enables scalable training on large datasets.
2. Gradient estimate variance ∝ $1/b$ — batch size is a key hyperparameter.
3. SGD noise provides implicit regularization — helps generalization.
4. Learning rate schedules and momentum improve convergence.
5. Shuffle data, zero gradients, and use appropriate batch size for hardware.

---

## Linear Scaling Rule for Batch Size

When increasing batch size by factor $k$, scale learning rate by $k$ (linear scaling rule) or $\sqrt{k}$ (conservative) to maintain similar optimization dynamics:

$$
\eta_{\text{new}} = k \cdot \eta_{\text{base}}
$$
> **Readable form:** Larger batches need proportionally larger learning rates for equivalent parameter updates per epoch.

```python
# Empirical starting points
base_batch, base_lr = 64, 0.01
new_batch = 256
scale_factor = new_batch / base_batch
new_lr = base_lr * scale_factor
print(f"Scaled lr for batch {new_batch}: {new_lr}")
```

Large-batch training may need **warmup** and longer schedules to match small-batch generalization ([Chapter 08](../chapter-08-optimization/README.md)).

---

## Simulating Gradient Noise

Mini-batch gradient variance decreases with batch size — visualize the effect:

```python
import torch
import numpy as np

true_grad = torch.tensor([1.0, -0.5, 2.0])
batch_sizes = [1, 8, 64, 256]
n_samples = 1000

for b in batch_sizes:
    noise = torch.randn(n_samples, 3) / np.sqrt(b)
    estimates = true_grad + noise
    print(f"batch={b:3d}: std of grad estimate = {estimates.std(0).mean():.4f}")
```

Smaller batches explore the loss landscape more aggressively — one mechanism behind implicit [regularization](./section-04-regularization.md).

---

## Reflection Questions

1. Why is mini-batch SGD preferred over true SGD ($b=1$) on GPUs?
2. How does momentum interact with noisy gradient estimates?
3. What Robbins-Monro conditions guarantee SGD convergence?
4. When would you increase batch size during training?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.9. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: SGD](../../GLOSSARY.md#stochastic-gradient-descent) | [Gradient Descent](../../GLOSSARY.md#gradient-descent)

---

**Next:** [Section 5.10 — Building Machine Learning Algorithms](./section-10-building-machine-learning-algorithms.md)
