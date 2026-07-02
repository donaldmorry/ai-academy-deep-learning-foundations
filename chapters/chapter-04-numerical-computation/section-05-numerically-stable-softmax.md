# Section 4.5: Numerically Stable Softmax

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4.1  
> **Prerequisites:** [Section 4.1](./section-01-overflow-and-underflow.md); [Section 3.7](../chapter-03-probability-information-theory/section-07-kl-divergence-and-cross-entropy.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

The [softmax](../../GLOSSARY.md#softmax) function converts logits $\mathbf{z} \in \mathbb{R}^k$ into a valid probability vector. Naive implementation $\exp(z_i)/\sum_j \exp(z_j)$ overflows and underflows in floating-point ([Section 4.1](./section-01-overflow-and-underflow.md)). Production code uses the **max-subtraction trick** and computes **log-softmax** directly — never `log(softmax(x))` as two separate steps.

Pairing **log-softmax** with **negative log-likelihood** ([cross-entropy](../../GLOSSARY.md#cross-entropy)) is the standard stable classification pipeline in PyTorch and TensorFlow.

---

## Stable Softmax Derivation

Define $m = \max_j z_j$. Subtract $m$ from all logits:

$$
\text{softmax}(z_i) = \frac{\exp(z_i)}{\sum_j \exp(z_j)} = \frac{\exp(z_i - m)}{\sum_j \exp(z_j - m)}
$$
> **Readable form:** Softmax unchanged after subtracting the same constant from every logit.

**Proof sketch:** multiply numerator and denominator by $e^{-m}$; the factor cancels.

**Numerical benefits:**
- Largest exponent is $\exp(0) = 1$ — no overflow
- Denominator includes at least one $\exp(0) = 1$ — no zero denominator from uniform underflow

```python
import numpy as np

def stable_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z_shifted = z - z.max()
    exp_z = np.exp(z_shifted)
    return exp_z / exp_z.sum()

# Extreme logits that break naive softmax
z = np.array([1000.0, 1001.0, 999.0])

naive = lambda z: np.exp(z) / np.exp(z).sum()  # overflow in float32
print(f"Naive (float32): {naive(z.astype(np.float32))}")
print(f"Stable:          {stable_softmax(z)}")
# Stable: [0.2447, 0.6652, 0.0900] — sums to 1
```

---

## Log-Sum-Exp Trick

To compute $\log\sum_j \exp(z_j)$ stably:

$$
\log\sum_{j=1}^{k} \exp(z_j) = m + \log\sum_{j=1}^{k} \exp(z_j - m), \quad m = \max_j z_j
$$
> **Readable form:** Log-sum-exp = max logit + log of sum of shifted exponentials.

This is the [log-sum-exp](../../GLOSSARY.md#log-sum-exp) function — building block for log-softmax and log-partition functions.

```python
import numpy as np

def log_sum_exp(z):
    m = np.max(z)
    return m + np.log(np.sum(np.exp(z - m)))

def log_softmax(z):
    return z - log_sum_exp(z)

z = np.array([1000.0, 1001.0, 999.0])
log_probs = log_softmax(z)
print(f"log_softmax: {log_probs}")
print(f"exp sums to: {np.exp(log_probs).sum():.6f}")  # 1.0
```

---

## Why Not `log(softmax(x))`?

Goodfellow's warning: if numerator terms underflow to zero in softmax, then `log(0) = -inf` even when the analytical log-probability is finite.

**Wrong:**
```python
# NEVER do this
probs = stable_softmax(z)
log_probs = np.log(probs)  # can be -inf when prob underflows to 0
```

**Right:**
```python
log_probs = log_softmax(z)  # single stable pass
```

---

## Log-Softmax + NLL = Cross-Entropy

For true class index $y$:

$$
L = -\log \text{softmax}(\mathbf{z})_y = -\left(z_y - \log\sum_j \exp(z_j)\right)
$$
> **Readable form:** Loss = negative of (true logit minus log-sum-exp of all logits).

PyTorch `F.cross_entropy` fuses log-softmax and NLL:

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.1],
                       [0.5, 3.0, 0.2]], dtype=torch.float64)
targets = torch.tensor([0, 1])

# Fused — numerically stable
loss_fused = F.cross_entropy(logits, targets)

# Manual stable version
log_probs = F.log_softmax(logits, dim=-1)
loss_manual = F.nll_loss(log_probs, targets)

print(f"Fused: {loss_fused.item():.6f}, Manual: {loss_manual.item():.6f}")
assert torch.allclose(loss_fused, loss_manual)
```

Use `nn.CrossEntropyLoss` for multiclass; `nn.BCEWithLogitsLoss` for binary (applies sigmoid in stable form internally).

---

## Binary Case: Log-Sigmoid

Binary cross-entropy should use **logits** directly:

$$
\log \sigma(z) = z - \log(1 + e^z) = -\log(1 + e^{-z})
$$
> **Readable form:** Log-sigmoid = logit minus log(1 + exp(logit)).

The **logistic sigmoid** saturates for large $|z|$; `BCEWithLogitsLoss` uses the log-sum-exp form to avoid computing $\sigma(z)$ explicitly.

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([10.0, -10.0, 0.0])
targets = torch.tensor([1.0, 0.0, 1.0])

# Stable
loss_stable = F.binary_cross_entropy_with_logits(logits, targets)

# Unstable manual
probs = torch.sigmoid(logits)
loss_manual = F.binary_cross_entropy(probs, targets)

print(f"BCEWithLogits: {loss_stable.item():.4f}")
print(f"Manual BCE:    {loss_manual.item():.4f}")
```

---

## Temperature Scaling

**Temperature** $T$ scales logits before softmax:

$$
\text{softmax}(z_i / T)
$$
> **Readable form:** Higher temperature → softer (more uniform) probabilities; lower → sharper.

$T \to 0$ approaches argmax; $T \to \infty$ approaches uniform. Used in knowledge distillation and calibration.

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.0])
for T in [0.5, 1.0, 2.0, 5.0]:
    probs = F.softmax(logits / T, dim=0)
    print(f"T={T}: {probs.numpy().round(3)}")
```

---

## Worked Example: Comparing Stable vs Naive Loss

```python
import numpy as np

def naive_cross_entropy(logits, target):
    exp_l = np.exp(logits)
    probs = exp_l / exp_l.sum()
    return -np.log(probs[target])

def stable_cross_entropy(logits, target):
    m = logits.max()
    log_sum = m + np.log(np.sum(np.exp(logits - m)))
    return log_sum - logits[target]

# Moderate logits — both work
z = np.array([3.0, 1.0, 0.0], dtype=np.float64)
print(f"Moderate — naive: {naive_cross_entropy(z, 0):.4f}, stable: {stable_cross_entropy(z, 0):.4f}")

# Extreme logits — naive breaks
z_extreme = np.array([500.0, 501.0, 499.0], dtype=np.float32)
try:
    print(f"Extreme naive: {naive_cross_entropy(z_extreme, 0)}")
except:
    print("Extreme naive: failed")
print(f"Extreme stable: {stable_cross_entropy(z_extreme.astype(np.float64), 0):.4f}")
```

---

## Common Mistakes

1. **`log(softmax(x))` as two operations** — use log-softmax.
2. **Applying sigmoid before BCE** — use `BCEWithLogitsLoss`.
3. **Forgetting `dim` argument** in batched softmax — softmax over class dimension, not batch.
4. **Mixing float16 logits without fused loss** — underflow risk increases.
5. **Reimplementing softmax in custom layers** without max subtraction.

---

## Key Takeaways

1. Subtract max logit before exp — softmax is invariant to this shift.
2. Log-sum-exp stably computes the normalizing constant in log-space.
3. Log-softmax + NLL = cross-entropy; PyTorch fuses them.
4. BCEWithLogitsLoss applies the same stability principle to binary classification.
5. Never take log of a separately computed softmax.

---

## Reflection Questions

1. Prove that softmax is unchanged when all logits are shifted by the same constant.
2. Why does log-sum-exp require subtracting the max before exponentiating?
3. What does `nn.CrossEntropyLoss` do internally that `softmax + NLL` does not?
4. How does temperature affect the entropy of the output distribution?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Softmax](../../GLOSSARY.md#softmax) | [Log-Sum-Exp](../../GLOSSARY.md#log-sum-exp)
- [Section 6.7 — Softmax and Multinomial Outputs](../chapter-06-deep-feedforward-networks/section-07-softmax-and-multinomial-outputs.md)

---

**Next:** [Section 4.6 — Jacobian and Hessian Computation](./section-06-jacobian-and-hessian-computation.md)



