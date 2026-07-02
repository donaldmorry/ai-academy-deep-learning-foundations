# Section 7.6: Dropout

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 7.12  
> **Prerequisites:** [Section 7.5](./section-05-early-stopping.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Dropout** (Srivastava et al., 2014) randomly zeros activations during training. Each neuron is **dropped** with probability $p$ (kept with probability $1-p$). The network must learn redundant representations because any subset of neurons may be unavailable.

Goodfellow interprets dropout as training an **exponential ensemble** of thinned networks that share weights. At test time, a single network with scaled activations approximates the ensemble average.

---

## Forward Pass Mathematics

Let $\mathbf{h}$ be a layer's activations. During training, sample a binary mask $\mathbf{m} \sim \text{Bernoulli}(1-p)$ element-wise:

$$
\tilde{\mathbf{h}} = \mathbf{m} \odot \mathbf{h}
$$
> **Readable form:** Dropped activations = random binary mask times original activations - zeros replace dropped units.

**Inverted dropout** (standard in PyTorch) scales activations during training so inference needs no adjustment:

$$
\tilde{\mathbf{h}} = \frac{\mathbf{m} \odot \mathbf{h}}{1-p}
$$
> **Readable form:** During training, divide by keep probability so expected activation magnitude matches inference.

At **inference**, use $\mathbf{h}$ directly - no mask, no scaling.

---

## Train vs Inference Mode

| Mode | Behavior |
|------|----------|
| `model.train()` | Dropout active; random masks each forward pass |
| `model.eval()` | Dropout disabled; deterministic forward pass |

Forgetting `model.eval()` at test time injects random noise and degrades accuracy - a common production bug.

```python
import torch
import torch.nn as nn

class MLPWithDropout(nn.Chapter):
  def __init__(self, dim_in, dim_hidden, dim_out, p=0.5):
    super().__init__()
    self.fc1 = nn.Linear(dim_in, dim_hidden)
    self.dropout = nn.Dropout(p=p)  # inverted dropout
    self.fc2 = nn.Linear(dim_hidden, dim_out)

  def forward(self, x):
    x = torch.relu(self.fc1(x))
    x = self.dropout(x)  # active only in train mode
    return self.fc2(x)
```

---

## Dropout Rate Selection

Typical dropout probability $p$ by layer type:

| Layer | Common $p$ | Rationale |
|-------|-----------|-----------|
| Hidden fully connected | 0.5 | Original paper default |
| Input layer | 0.2-0.3 | Preserve input information |
| Convolutional (spatial) | 0.1-0.3 | Spatial dropout or lower $p$ |
| Output layer | 0.0 | Usually no dropout before softmax |
| Embedding | 0.1-0.5 | Word dropout in NLP |

Higher $p$ = stronger regularization but slower convergence. Tune on validation data.

---

## Ensemble Interpretation

With $n$ neurons, there are $2^n$ possible sub-networks. Training with dropout samples a different sub-network each mini-batch. The test-time network uses **weight scaling** to approximate:

$$
\mathbb{E}_{\mathbf{m}}[f(\mathbf{x}; \mathbf{m} \odot \theta)] \approx f(\mathbf{x}; \theta)
$$
> **Readable form:** Expected prediction over random masks ≈ prediction from full network at test time.

Exact ensemble averaging would require exponential forward passes - impractical. Inverted dropout makes the single forward pass a good approximation.

---

## Relationship to Bagging

| Bagging | Dropout |
|---------|---------|
| Separate models on bootstrap samples | Shared weights; different sub-networks per step |
| Average predictions at test time | Scale activations to approximate average |
| $B$ independent trainings | One training with stochastic structure |

Dropout is **computationally cheaper** than training hundreds of bagged networks.

---

## Dropout and Co-Adaptation

Without dropout, neurons can **co-adapt**: unit A corrects errors of unit B, and neither learns robust features alone. Dropout breaks co-adaptation by randomly removing partners, forcing each neuron to be useful independently.

This parallels **data augmentation**: both prevent reliance on fragile, correlated patterns.

---

## Variants

### DropConnect

Drop weights instead of activations: $\tilde{W} = M \odot W$.

### Spatial Dropout

For conv layers, drop entire **feature maps** rather than individual pixels - prevents surviving channels from carrying dropped channel information.

```python
# PyTorch: nn.Dropout2d drops whole channels
self.spatial_drop = nn.Dropout2d(p=0.2)
```

### Alpha Dropout

For **SELU** activations - maintains self-normalizing properties when units are dropped.

### Monte Carlo Dropout

Keep dropout active at inference; run multiple forward passes for **uncertainty estimates** (Gal & Ghahramani, 2016).

---

## Dropout in Convolutional Networks

Applying `nn.Dropout` after flattening is common but late. Better practice:

- `Dropout2d` after conv blocks
- Lower dropout rates (conv layers have fewer parameters per activation)
- Combine with batch normalization ([Section 8.7](../chapter-08-optimization/section-07-batch-normalization.md))

In modern ResNet-style architectures, dropout is often **omitted** in favor of strong augmentation and weight decay - but remains valuable on smaller datasets.

---

## Interaction with Batch Normalization

Batch norm uses batch statistics that depend on which neurons are active. Research shows:

- Placing dropout **after** batch norm is generally preferred
- Very high dropout + batch norm can conflict; reduce one if validation suffers
- In Transformers, dropout replaces batch norm entirely

---

## Bayesian Interpretation

Dropout training approximates **variational inference** in Bayesian neural networks. The dropped network samples from an approximate posterior over weights. This justifies Monte Carlo dropout for uncertainty quantification, though the approximation is loose.

---

## When Dropout Helps

- Fully connected layers on **small/medium** datasets
- MLPs prone to overfitting
- Models with **many parameters** relative to data
- Ensemble-like robustness without multiple models

---

## When Dropout Hurts

| Situation | Why |
|-----------|-----|
| Very large datasets | Unnecessary; slows training |
| Batch size = 1 | Noisy gradients compound with dropout |
| Already heavy augmentation + L2 | Over-regularization |
| Some RNN setups | Standard dropout breaks temporal flow - use variational dropout |

---

## Full Training Example

```python
import torch
import torch.nn as nn
import torch.optim as optim

model = MLPWithDropout(784, 256, 10, p=0.5)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

model.train()
for x, y in train_loader:
  optimizer.zero_grad()
  logits = model(x)
  loss = criterion(logits, y)
  loss.backward()
  optimizer.step()

model.eval()
with torch.no_grad():
  correct = sum(model(x).argmax(1).eq(y).sum().item()
            for x, y in test_loader)
```

---

## Comparison with Other Regularizers

| Technique | Mechanism | Test-time cost |
|-----------|-----------|----------------|
| L2 | Penalize large weights | None |
| Dropout | Random sub-networks | None (inverted) |
| Early stopping | Limit training steps | None |
| Input noise | Corrupt features | None |
| Data augmentation | Expand effective data | None |

Dropout combines well with L2 and augmentation; reduce strengths when stacking.

---

## Key Takeaways

1. Dropout trains an ensemble of thinned networks sharing weights.
2. Use **inverted dropout** - scale during training, plain forward pass at inference.
3. Always call `model.eval()` before validation and deployment.
4. Typical hidden-layer rate: $p = 0.5$; lower for conv and input layers.
5. Spatial dropout drops feature maps; standard dropout drops individual activations.

---

## Reflection Questions

1. Why does inverted dropout divide by $(1-p)$ during training?
2. What happens if you forget to switch to eval mode at test time?
3. How does dropout differ from L2 in the functions it penalizes?
4. Why might dropout be less effective on ImageNet-scale data than on CIFAR-10?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 7.12. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Srivastava, N., et al. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*.
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.

---

**Next:** [Section 7.7 - Adversarial Training](./section-07-adversarial-training.md)



