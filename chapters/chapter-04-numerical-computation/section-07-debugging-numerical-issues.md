# Section 4.7: Debugging Numerical Issues

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4 (practical themes)  
> **Prerequisites:** [Sections 4.1–4.6](./section-01-overflow-and-underflow.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Numerical failures in deep learning are often **silent** — NaN gradients propagate invisibly until loss explodes or accuracy flatlines. Goodfellow's Chapter 4 themes, combined with practical methodology, demand systematic debugging: detect anomalies early, verify gradients, monitor scales, and isolate the failing operation.

This section is the practitioner's survival guide when training "should work" but doesn't.

---

## The NaN Propagation Problem

Once any value becomes NaN or Inf, **all downstream arithmetic** involving it becomes NaN. A single unstable softmax in batch 847 may not surface until batch 1200 when that neuron dominates a layer.

**Rule:** Check `torch.isfinite(loss)` every step during development.

```python
import torch

def safe_training_step(model, optimizer, batch_x, batch_y, criterion):
    optimizer.zero_grad()
    logits = model(batch_x)
    loss = criterion(logits, batch_y)

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {loss.item()}")

    loss.backward()

    # Check gradients before step
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Non-finite gradient in {name}")

    optimizer.step()
    return loss.item()
```

---

## Gradient Checking

**Gradient checking** verifies analytical gradients from [backpropagation](../chapter-06-deep-feedforward-networks/section-05-backpropagation-derivation.md) against finite-difference approximations:

$$
\frac{\partial f}{\partial \theta_i} \approx \frac{f(\theta_i + \epsilon) - f(\theta_i - \epsilon)}{2\epsilon}
$$
> **Readable form:** Numerical derivative ≈ (function at $\theta + \epsilon$ minus function at $\theta - \epsilon$) / $2\epsilon$.

Use $\epsilon \approx 10^{-5}$ to $10^{-7}$. Relative error should be $< 10^{-5}$ for double precision, looser for float32.

```python
import torch
import numpy as np

def gradient_check(f, theta, eps=1e-5, tol=1e-4):
    """f: callable returning scalar loss. theta: parameter tensor."""
    theta = theta.detach().clone().requires_grad_(True)
    analytical = torch.autograd.grad(f(theta), theta)[0]

    numerical = torch.zeros_like(theta)
    flat = theta.flatten()
    for i in range(flat.numel()):
        orig = flat[i].item()
        flat[i] = orig + eps
        plus = f(theta).item()
        flat[i] = orig - eps
        minus = f(theta).item()
        flat[i] = orig
        numerical.view(-1)[i] = (plus - minus) / (2 * eps)

    diff = (analytical - numerical).abs()
    denom = analytical.abs() + numerical.abs() + 1e-8
    rel_error = (diff / denom).max().item()
    print(f"Max relative error: {rel_error:.2e} (tol={tol})")
    return rel_error < tol

# Example: quadratic
theta = torch.tensor([1.0, 2.0], requires_grad=True)
f = lambda t: (t**2).sum()
gradient_check(f, theta)
```

**When to use:** custom layers, new loss functions, research prototypes — not every PyTorch `nn.Linear` forward pass.

**Disable dropout/batch norm** during checking — stochasticity breaks finite differences.

---

## Anomaly Detection in PyTorch

```python
import torch

# Pinpoint which backward op produced NaN
torch.autograd.set_detect_anomaly(True)

# After debugging, disable — significant slowdown
# torch.autograd.set_detect_anomaly(False)
```

Also useful: `torch.nn.utils.clip_grad_norm_` to bound gradient magnitude before it corrupts weights.

---

## Monitoring Activation and Gradient Scales

**Vanishing/exploding** signals appear in histograms:

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| Activations → 0 | Saturating sigmoid/tanh | Switch to ReLU |
| Activations → huge | No normalization | Batch norm, lower lr |
| Gradients → 0 | Dead ReLUs, deep chain | Residual connections, init |
| Gradients → huge | Loss spike, bad lr | Clip gradients, reduce lr |

```python
import torch
import torch.nn as nn

def log_tensor_stats(name, t):
    print(f"{name:20s} | mean={t.mean():.4f} std={t.std():.4f} "
          f"min={t.min():.4f} max={t.max():.4f}")

model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
x = torch.randn(32, 784)

h = model[0](x)
log_tensor_stats("after linear", h)
h = model[1](h)
log_tensor_stats("after ReLU", h)
```

TensorBoard `add_histogram` for weights, activations, gradients each epoch.

---

## Learning Rate and Loss Scale

Loss spikes often trace to:

1. **Learning rate too high** — first knob to turn
2. **Bad initialization** — weights too large
3. **Unstable loss** — custom loss without log-space ([Section 4.5](./section-05-numerically-stable-softmax.md))
4. **Mixed precision without scaling** — float16 underflow in gradients

**Gradient clipping** (global norm):

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

## Isolating the Failing Component

Binary search the pipeline:

1. **Single batch overfit** — can model memorize 1 batch? If not, bug in forward/backward.
2. **Remove augmentations** — data pipeline corruption?
3. **Replace custom layer with known-good** — isolate new code.
4. **CPU vs GPU** — nondeterminism or dtype differences?
5. **Disable AMP** — mixed precision issue?

```python
# Minimal overfit test
model.train()
tiny_x = batch_x[:8].clone()
tiny_y = batch_y[:8].clone()

for step in range(200):
    loss = criterion(model(tiny_x), tiny_y)
    if not torch.isfinite(loss):
        print(f"Failed at step {step}")
        break
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
else:
    print(f"Final loss on 8 examples: {loss.item():.6f}")  # should → ~0
```

---

## Common Numerical Bug Patterns

1. **Softmax before log** — use log-softmax ([Section 4.5](./section-05-numerically-stable-softmax.md))
2. **Division without epsilon** — `x / x.sum()` when sum is 0
3. **Square root of negative** — in custom distance losses
4. **Log of negative** — in custom likelihoods
5. **Integer division** in Python 2 style — use `//` vs `/` deliberately
6. **Reduction over wrong dimension** — mean loss per batch vs per sample

---

## Weight Initialization Sanity

If initial activations are $\mathcal{O}(100)$ or $\mathcal{O}(10^{-8})$, training is doomed before step 1. Xavier/He initialization targets unit-variance activations ([Chapter 06](../chapter-06-deep-feedforward-networks/README.md)).

```python
import torch.nn as nn

layer = nn.Linear(1000, 1000)
nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
x = torch.randn(64, 1000)
out = torch.relu(layer(x))
print(f"Output std after He init: {out.std():.3f}")  # ≈ 1
```

---

## Common Mistakes

1. **Training for hours before checking loss.isfinite()** — catch on step 1.
2. **Gradient checking with dropout enabled** — stochastic breaks finite diff.
3. **Using too large $\epsilon$ in grad check** — truncation error dominates.
4. **Ignoring data preprocessing bugs** — NaN in input features.
5. **Assuming library bug before checking custom loss** — usually your code.

---

## Key Takeaways

1. NaN propagates silently — check finiteness every step during development.
2. Gradient checking validates custom derivatives against finite differences.
3. Monitor activation and gradient histograms for scale pathologies.
4. Single-batch overfit test isolates model bugs from data issues.
5. Stable softmax, proper init, and gradient clipping prevent most numerical failures.

---

## Reflection Questions

1. Why must dropout be disabled during gradient checking?
2. What does a single-batch overfit test tell you if it fails?
3. When does `clip_grad_norm_` help vs masking a root cause?
4. How does `set_detect_anomaly(True)` locate the backward op that produced NaN?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 11 — Practical Methodology](../chapter-11-practical-methodology/README.md)
- [Section 4.5 — Numerically Stable Softmax](./section-05-numerically-stable-softmax.md)

---

**Next:** [Section 4.8 — Linear Least Squares](./section-08-linear-least-squares.md)



