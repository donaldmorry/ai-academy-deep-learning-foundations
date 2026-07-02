# Section 7.2: L2 and L1 Weight Decay

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 7.8  
> **Prerequisites:** [Section 7.1](./section-01-regularization-strategies.md); [Chapter 05 - Machine Learning Basics](../chapter-05-machine-learning-basics/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Weight Decay in Practice

**Weight decay** is the most common explicit regularizer in deep learning. During each optimization step, weights are pulled toward zero in addition to moving along the loss gradient. In frameworks, this often appears as an L2 penalty on weights (but not biases) in the loss function.

For a weight vector $\mathbf{w}$, L2 regularization adds:

$$
\Omega(\mathbf{w}) = \frac{1}{2} \|\mathbf{w}\|_2^2 = \frac{1}{2} \sum_i w_i^2
$$
> **Readable form:** L2 penalty = half the sum of squared weights.

The full objective for a layer:

$$
J(\mathbf{w}) = L(\mathbf{w}) + \frac{\alpha}{2} \|\mathbf{w}\|_2^2
$$
> **Readable form:** Total loss = task loss + (alpha / 2) × sum of squared weights.

---

## Gradient Update with L2

Taking the gradient and applying gradient descent:

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta \left( \nabla_{\mathbf{w}} L + \alpha \mathbf{w} \right) = (1 - \eta\alpha)\mathbf{w} - \eta \nabla_{\mathbf{w}} L
$$
> **Readable form:** New weights = (slightly shrunk old weights) minus learning rate times loss gradient.

The factor $(1 - \eta\alpha)$ **multiplicatively shrinks** weights each step - hence "weight decay." With small $\eta\alpha$, this is a gentle pull toward zero that prevents weights from growing arbitrarily large.

**Typical values:** $\alpha \in [10^{-5}, 10^{-3}]$ for Adam; sometimes higher for SGD. Always tune on validation data.

---

## L2 as a Gaussian Prior (MAP)

Under a Gaussian prior $p(\mathbf{w}) = \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$:

$$
\log p(\mathbf{w}) = -\frac{1}{2\sigma^2}\|\mathbf{w}\|_2^2 + \text{const}
$$
> **Readable form:** Log prior penalizes large weights quadratically - bigger weights are exponentially less probable.

Maximizing $\log p(\mathbf{w} \mid \mathcal{D})$ yields L2 penalty with $\alpha = 1/\sigma^2$. **Interpretation:** L2 prefers many small weights over a few huge ones - a smooth, diffuse solution.

---

## L1 Regularization and Sparsity

L1 penalty:

$$
\Omega(\mathbf{w}) = \|\mathbf{w}\|_1 = \sum_i |w_i|
$$
> **Readable form:** L1 penalty = sum of absolute values of weights.

Corresponds to a **Laplace prior** - heavier tails than Gaussian, encouraging **exact zeros**. Subgradient at zero makes some weights stick at 0:

$$
\frac{\partial}{\partial w_i} |w_i| = \text{sign}(w_i) \quad (w_i \neq 0)
$$
> **Readable form:** This derivative measures local sensitivity: a larger magnitude means the output changes more for a small input change.

**Use cases:**

- Feature selection in linear models
- Sparse autoencoders ([Chapter 14](../chapter-14-autoencoders/README.md))
- Less common in standard CNN/Transformer training (L2 dominates)

| Property | L2 | L1 |
|----------|----|----|
| Prior | Gaussian | Laplace |
| Effect on weights | Small, diffuse | Sparse, many zeros |
| Gradient at $w_i=0$ | Smooth ($\propto w_i$) | Undefined (subgradient) |
| Typical in deep nets | Yes (default) | Occasionally |

---

## Weight Norm Monitoring

Track $\|\mathbf{w}\|_2$ per layer during training:

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

def weight_norms(model):
    for name, param in model.named_parameters():
        if "weight" in name:
            print(f"{name}: {param.data.norm().item():.4f}")

# After training epochs - norms should stabilize, not explode
weight_norms(model)
```

**Red flags:**

- Norms growing without bound → increase $\alpha$ or check learning rate
- Norms collapsing to ~0 → $\alpha$ too large; model underfitting

---

## L2 vs Weight Decay in Adam (AdamW)

For **SGD**, L2 penalty in the loss and weight decay in the update are equivalent. For **Adam**, they are **not** - adaptive learning rates scale the L2 gradient differently per parameter.

**AdamW** (Loshchilov & Hutter) decouples weight decay:

$$
\theta_{t+1} = \theta_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda \theta_t
$$
> **Readable form:** Adam update minus a separate direct shrinkage of weights (not scaled by adaptive moments).

This is the modern default for Transformers and many vision models. Covered in depth in [Chapter 08, Section 8.6](../chapter-08-optimization/section-06-adaptive-learning-rates.md).

---

## What to Regularize

| Parameter | Regularize? | Rationale |
|-----------|-------------|-----------|
| Weight matrices $\mathbf{W}$ | Yes | Dominant capacity |
| Biases $\mathbf{b}$ | Usually no | Few parameters; shift invariance |
| Batch norm $\gamma, \beta$ | Usually no | Scale/shift are useful degrees of freedom |
| Embedding tables | Sometimes light L2 | Prevent rare token blow-up |

Goodfellow notes that regularizing biases can slightly hurt underfitting already-underfitting models - biases only shift activations, not input sensitivity.

---

## Geometric Intuition

L2 constrains parameters to live inside a **hypersphere** of radius $\sqrt{2c/\alpha}$ (from the constrained formulation). L1 constrains to a **hyper-diamond** with corners on axes - corners correspond to sparse solutions where many coordinates are exactly zero.

For a 2D weight vector:

```
L2 constraint: circle     →  weights spread around
L1 constraint: diamond    →  corners on axes (one weight = 0)
```

---

## Implementation in PyTorch

```python
# Method 1: weight_decay in optimizer (preferred for AdamW-style)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# Method 2: explicit L2 in loss (manual, for analysis)
def loss_with_l2(outputs, targets, model, alpha=1e-4):
    ce = nn.functional.cross_entropy(outputs, targets)
    l2 = sum(p.pow(2).sum() for p in model.parameters() if p.requires_grad)
    return ce + alpha * l2
```

---

## Tuning Weight Decay: A Practical Protocol

1. **Start with defaults:** `weight_decay=1e-4` (AdamW) or `1e-5`-`1e-2` sweep for SGD on CNNs.
2. **Log train vs val loss** while sweeping $\alpha$ on a log scale: $[10^{-6}, 10^{-2}]$.
3. **Watch for underfitting:** If both train and val loss are high, reduce $\alpha$.
4. **Watch for overfitting:** Large train-val gap → increase $\alpha$ or add dropout/augmentation.

| Symptom | Action |
|---------|--------|
| Val loss ↑, train loss ↓ | Increase L2 or add dropout |
| Both losses high | Decrease L2; check LR and capacity |
| Weights exploding | Increase L2; reduce learning rate |

---

## Ridge Regression Connection

For linear models, L2-regularized least squares (**ridge regression**) has closed form:

$$
\mathbf{w}^* = (\mathbf{X}^\top \mathbf{X} + \alpha \mathbf{I})^{-1} \mathbf{X}^\top \mathbf{y}
$$
> **Readable form:** Optimal weights = (data covariance plus alpha times identity) inverse times data-target correlation.

The $\alpha \mathbf{I}$ term makes the matrix invertible even when features are collinear - a direct analogy to why L2 stabilizes deep network training when Hessians are ill-conditioned.

---

## Sparsity vs Shrinkage in Deep Networks

While L1 promotes exact zeros, deep networks rarely use heavy L1 on all layers because:

- Distributed representations benefit from many small activations, not few large ones.
- Hardware (GPUs) is optimized for dense matrix multiply.
- Dropout and L2 achieve generalization without structural sparsity.

Exception: **pruning** after training ([Chapter 11](../chapter-11-practical-methodology/README.md)) removes small weights post-hoc - combining L1 during training can accelerate pruning.

---

## Key Takeaways

1. L2 weight decay shrinks weights multiplicatively each step, preferring diffuse solutions.
2. L1 encourages sparsity via a Laplace prior - more common in linear/sparse models.
3. L2 ≡ Gaussian prior in MAP; the penalty strength $\alpha$ inversely relates to prior variance.
4. AdamW decouples weight decay from adaptive gradients - use it with Adam, not raw L2 in loss.
5. Monitor weight norms; exploding norms signal insufficient regularization.

---

## Reflection Questions

1. Why does L2 prefer many small weights over one large weight with the same norm?
2. Derive the weight decay update for vanilla SGD and show equivalence to L2 in the loss.
3. When would L1 be preferable to L2 in a deep network?
4. Why are biases typically excluded from weight decay?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 7.8. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). [https://arxiv.org/abs/1711.05101](https://arxiv.org/abs/1711.05101)
- Course 3 - [Section 7.1: Regularization Strategies](./section-01-regularization-strategies.md)

---

**Next:** [Section 7.3 - Dataset Augmentation](./section-03-dataset-augmentation.md)
