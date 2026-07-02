# Section 8.3: Basic Algorithms

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.3.2  
> **Prerequisites:** [Section 8.2](./section-02-challenges-in-neural-network-optimization.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Gradient Descent Family

All first-order deep learning optimizers descend the loss using gradient information. Goodfellow presents a hierarchy from full-batch gradient descent through stochastic variants that trade accuracy for speed.

---

## Batch Gradient Descent

Uses the **entire** training set per update:

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t), \quad J(\theta) = \frac{1}{m}\sum_{i=1}^{m} L^{(i)}(\theta)
$$
> **Readable form:** New parameters = old parameters minus learning rate times gradient of full training loss.

**Pros:** Accurate gradient direction; deterministic convergence for convex problems.  
**Cons:** $O(m)$ per step - impractical for millions of examples; one update per epoch.

Rarely used in deep learning except for small datasets or as a theoretical baseline.

---

## Stochastic Gradient Descent (SGD)

Updates on **one example** at a time:

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L^{(i_t)}(\theta_t)
$$
> **Readable form:** Update using gradient from a single random training example.

**Pros:** Cheap per step; noisy gradient aids generalization.  
**Cons:** High variance; loss curve oscillates; needs learning rate tuning.

---

## Mini-Batch SGD

The practical standard - batch $\mathcal{B}$ of size $b$:

$$
\theta_{t+1} = \theta_t - \eta \cdot \frac{1}{b} \sum_{i \in \mathcal{B}} \nabla_\theta L^{(i)}(\theta_t)
$$
> **Readable form:** Update using average gradient over a mini-batch of size b.

| Batch size $b$ | Character |
|----------------|-----------|
| 1 | Maximum noise, slow on GPU |
| 32-256 | Common default for CNNs |
| 1024+ | Large-scale training; needs LR scaling |

Mini-batches exploit **vectorized** GPU operations while retaining useful gradient noise.

---

## Learning Rate $\eta$

The most important hyperparameter. Effects:

| $\eta$ too small | $\eta$ too large |
|------------------|------------------|
| Slow convergence | Divergence, NaN loss |
| Stuck on plateaus | Oscillation across ravines |
| Safe but wasteful | May skip good minima |

**Typical ranges:** $10^{-4}$ to $10^{-1}$ depending on architecture, optimizer, and batch size. Always sweep on validation loss.

---

## Epochs, Iterations, and Steps

| Term | Definition |
|------|------------|
| **Iteration** | One parameter update (one mini-batch) |
| **Epoch** | One pass through entire training set |
| **Step** | Synonym for iteration |

Updates per epoch = $\lceil m / b \rceil$.

---

## SGD with Momentum Preview

Plain SGD struggles in ravines. Momentum ([Section 8.4](./section-04-momentum-and-nesterov-accelerated-gradient.md)) accumulates velocity:

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla J(\theta_t)
$$
> **Readable form:** This derivative measures local sensitivity: a larger magnitude means the output changes more for a small input change.

For most deep learning, start with Adam or SGD+momentum rather than vanilla SGD.

---

## PyTorch Implementation

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
criterion = nn.CrossEntropyLoss()
loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

for epoch in range(num_epochs):
  for x, y in loader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
```

`optimizer.zero_grad()` clears accumulated gradients - PyTorch sums gradients by default across backward calls.

---

## Batch Size Effects on Generalization

Keskar et al. (2016) observed that **large-batch** training can converge to **sharp minima** with worse generalization. Practical guidance:

- Use the largest batch that fits GPU memory **after** tuning LR
- If generalization suffers, reduce batch size or add regularization
- **Linear LR scaling:** multiply LR by $k$ when multiplying batch size by $k$

---

## Data Shuffling

SGD assumes random sampling. Always **shuffle** training data each epoch:

```python
DataLoader(dataset, batch_size=64, shuffle=True)
```

Ordered data (e.g., sorted by class) biases gradient estimates and slows convergence.

---

## Gradient Accumulation

Simulate large batches with limited memory:

```python
accumulation_steps = 4
for i, (x, y) in enumerate(loader):
  loss = criterion(model(x), y) / accumulation_steps
  loss.backward()
  if (i + 1) % accumulation_steps == 0:
    optimizer.step()
    optimizer.zero_grad()
```

Effective batch size = $b \times \text{accumulation\_steps}$.

---

## When to Use Vanilla SGD

| Scenario | Recommendation |
|----------|----------------|
| CNN image classification (fine-tune) | SGD + momentum + schedule |
| Transformer training | AdamW |
| Small tabular MLP | Adam |
| Research baseline | SGD with careful LR sweep |

SGD with momentum often achieves **better final generalization** on vision tasks given sufficient tuning time; Adam converges faster initially.

---

## Convergence Criteria

Stop training when:

- Validation loss plateaus ([Section 7.5](../chapter-07-regularization/section-05-early-stopping.md))
- Fixed epoch budget exhausted
- Gradient norm below threshold (rare in deep learning)

There is no guarantee of global convergence - monitor validation metrics.

---

## Comparison Table

| Algorithm | Gradient | Updates/epoch | Memory | Noise |
|-----------|----------|---------------|--------|-------|
| Batch GD | Full | 1 | High | None |
| SGD | 1 example | $m$ | Low | High |
| Mini-batch | $b$ examples | $m/b$ | Medium | Medium |

---

## Learning Rate Warmup Preview

Start with small LR and increase linearly for first $T_{\text{warmup}}$ steps - stabilizes early training for large batches and Adam ([Section 8.8](./section-08-optimization-strategies.md)).

---

## Common Pitfalls

1. **Forgetting `zero_grad()`** - gradients accumulate incorrectly
2. **Not shuffling** - biased mini-batches
3. **Wrong loss reduction** - `reduction='sum'` vs `'mean'` affects effective LR
4. **Training in eval mode** - dropout/batch norm disabled incorrectly
5. **LR not scaled with batch size** - large batches need larger LR

---

## Connection to Backpropagation

SGD requires $\nabla_\theta L$ computed via **backpropagation** ([Chapter 06](../chapter-06-deep-feedforward-networks/README.md)). The optimizer is agnostic to how gradients are obtained - autograd handles the computation graph.

---

## Key Takeaways

1. **Mini-batch SGD** balances GPU efficiency with useful gradient noise.
2. **Learning rate** is the critical hyperparameter - sweep systematically.
3. Larger batches need **LR scaling** and may generalize differently.
4. Always **shuffle** training data and call `zero_grad()` before each update.
5. Vanilla SGD is a baseline; momentum and adaptive methods address its limitations.

---

## Reflection Questions

1. Why is full-batch gradient descent impractical for ImageNet?
2. How does mini-batch size affect the variance of gradient estimates?
3. What happens if you forget to shuffle the training data?
4. When might you prefer SGD over Adam despite slower initial convergence?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 8.3.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bottou, L. (2010). Large-scale machine learning with stochastic gradient descent.
- Goyal, P., et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. *arXiv*.

---

**Next:** [Section 8.4 - Momentum and Nesterov](./section-04-momentum-and-nesterov-accelerated-gradient.md)
