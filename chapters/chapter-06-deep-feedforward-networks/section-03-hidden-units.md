# Section 6.3: Hidden Units

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6.3  
> **Prerequisites:** [Section 6.2](./section-02-gradient-based-learning.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Activation functions** (applied to hidden **units**) introduce the nonlinearity that makes depth meaningful. Goodfellow Chapter 6.3 surveys the major choices — [ReLU](../../GLOSSARY.md#relu), leaky ReLU, sigmoid, tanh, maxout — analyzing gradient flow, saturation, and when each is appropriate.

The default in modern networks: **ReLU for hidden layers**, **softmax or sigmoid for outputs** (depending on task).

---

## Why Nonlinearity Is Required

If every layer is affine ($\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{b}$), the full network collapses:

$$
f(\mathbf{x}) = \mathbf{W}^{(L)}\cdots\mathbf{W}^{(1)}\mathbf{x} + \text{bias} = \mathbf{W}_{\text{eff}}\mathbf{x} + \mathbf{b}_{\text{eff}}
$$
> **Readable form:** Linear layers composed = single linear layer — depth wasted.

Nonlinear $g$ between affines prevents collapse: $\mathbf{h} = g(\mathbf{W}\mathbf{x} + \mathbf{b})$.

---

## ReLU: Rectified Linear Unit

$$
\text{ReLU}(z) = \max(0, z)
$$
> **Readable form:** Output = input if positive, else zero.

**Pros:**
- Fast to compute
- No saturation for $z > 0$ — gradient = 1
- Sparse activations (many zeros)

**Cons — dying ReLU:** if $z < 0$ always, gradient = 0; unit never recovers.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

z = torch.linspace(-2, 2, 5)
print(f"ReLU: {F.relu(z)}")
print(f"Gradient at z=-1: {(F.relu(z).sum()).backward() or z.grad}")  # use autograd

# Dying ReLU demo
w = torch.tensor([-1.0], requires_grad=True)
x = torch.tensor([1.0])
for step in range(5):
    loss = F.relu(w * x).sum()  # w*x < 0 → output 0
    if w.grad is not None: w.grad.zero_()
    loss.backward()
    print(f"step {step}: w={w.item():.4f}, grad={w.grad.item() if w.grad is not None else 0}")
    with torch.no_grad(): w -= 0.1 * (w.grad if w.grad is not None else 0)
```

---

## Leaky ReLU and Parametric ReLU

**Leaky ReLU:** small slope $\alpha$ for $z < 0$:

$$
\text{LeakyReLU}(z) = \begin{cases} z & z > 0 \\ \alpha z & z \leq 0 \end{cases}
$$
> **Readable form:** Negative inputs scaled by small $\alpha$ (e.g., 0.01) instead of zeroed.

Prevents dying ReLU — negative inputs still propagate gradient $\alpha$.

**PReLU:** $\alpha$ learned per channel.

```python
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.LeakyReLU(negative_slope=0.01),
    nn.Linear(256, 10)
)
```

---

## Sigmoid

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$
> **Readable form:** Squashes $\mathbb{R} \to (0,1)$ — interprets as probability.

**Pros:** smooth, bounded, useful for binary outputs.

**Cons:** **saturates** at 0 and 1 — gradient $\sigma'(z) = \sigma(z)(1-\sigma(z)) \approx 0$ at extremes → **vanishing gradients** in deep hidden layers.

Use for **output layer** (binary classification), not deep hidden stacks.

---

## Tanh

$$
\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}
$$
> **Readable form:** Squashes to $(-1, 1)$, zero-centered (unlike sigmoid).

Stronger gradients than sigmoid near origin but still saturates. Used in LSTM gates and some RNNs; largely replaced by ReLU in feedforward nets.

---

## Maxout

$$
\text{maxout}(z) = \max_{k \in \{1,\ldots,K\}} W_k z + b_k
$$
> **Readable form:** Max over $K$ linear functions — learns convex piecewise-linear activation.

Generalizes ReLU (which is maxout with $K=2$). More parameters per unit; less common in practice.

---

## Comparison Table

| Activation | Range | Gradient issues | Typical use |
|------------|-------|-----------------|-------------|
| ReLU | $[0, \infty)$ | Dying ReLU | Hidden layers (default) |
| Leaky ReLU | $(-\infty, \infty)$ | Mild | Hidden when dying ReLU observed |
| Sigmoid | $(0, 1)$ | Vanishing | Binary output |
| Tanh | $(-1, 1)$ | Vanishing | RNN gates, some hidden |
| Softmax | $(0,1)^k$, sum=1 | Stable with log | Multi-class output |
| Linear | $(-\infty,\infty)$ | None | Regression output |

---

## Output Layer Matching

| Task | Output activation | Loss |
|------|------------------|------|
| Binary classification | Sigmoid (or logits + BCEWithLogits) | BCE |
| Multi-class | Softmax (or logits + CrossEntropy) | Cross-entropy |
| Regression | Linear (identity) | MSE |
| Multi-label | Sigmoid per unit | BCE per label |

**Best practice:** pass **logits** to loss functions that apply sigmoid/softmax internally ([Section 4.5](../chapter-04-numerical-computation/section-05-numerically-stable-softmax.md)).

---

## Initialization Interacts with Activation

ReLU + large initial weights → many positive preactivations → dead units less likely but activations explode. **He initialization** scales variance by $2/n_{\text{in}}$ for ReLU; **Xavier** uses $1/n_{\text{in}}$ for tanh/sigmoid.

```python
import torch.nn as nn

layer = nn.Linear(512, 512)
nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')  # He init
```

---

## GELU and Swish: Smooth Alternatives

Modern transformers often use **GELU** (Gaussian Error Linear Unit):

$$
\text{GELU}(z) = z \cdot \Phi(z) \approx z \cdot \sigma(1.702 z)
$$
> **Readable form:** GELU = input times the standard normal CDF — smooth, non-monotonic near zero.

**Swish** (SiLU): $z \cdot \sigma(z)$ — self-gated, smooth everywhere.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

z = torch.linspace(-3, 3, 7)
print(f"ReLU:  {F.relu(z)}")
print(f"GELU:  {F.gelu(z).round(decimals=2)}")
print(f"Swish: {(z * torch.sigmoid(z)).round(decimals=2)}")

# Transformer block default
block = nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048,
                                    activation='gelu', batch_first=True)
```

GELU avoids the hard zero of ReLU — gradients flow for small negative inputs. Empirically strong in language and vision transformers; ReLU remains common in CNNs and smaller MLPs.

---

## Activation Saturation: Quantifying the Problem

Sigmoid gradient peaks at $z=0$ with $\sigma'(0) = 0.25$; for $|z| > 4$, gradient $\approx 0$:

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

z = np.linspace(-6, 6, 200)
sigmoid_grad = torch.sigmoid(torch.tensor(z)).numpy() * (1 - torch.sigmoid(torch.tensor(z)).numpy())
relu_grad = (np.array(z) > 0).astype(float)

# At z=4: sigmoid_grad ≈ 0.018; relu_grad = 1
print(f"Sigmoid grad at z=4: {sigmoid_grad[150]:.4f}")
print(f"ReLU grad at z=4:    {relu_grad[150]:.4f}")
```

Multiply 0.018 across 20 layers and gradients vanish — the practical reason sigmoid was abandoned for deep hidden stacks.

---

## Common Mistakes

1. **Sigmoid in deep hidden layers** — vanishing gradients.
2. **ReLU on output for regression** — clips negative predictions to 0.
3. **Softmax + CrossEntropyLoss on probabilities** — apply loss to logits.
4. **Ignoring dying ReLU** — check fraction of zero activations per layer.
5. **Same activation everywhere without reason** — output layer often differs from hidden.

---

## Key Takeaways

1. Hidden activations must be nonlinear or depth is pointless.
2. ReLU is the default hidden activation — fast, non-saturating for $z>0$.
3. Dying ReLU and vanishing gradients motivate leaky ReLU and careful init.
4. Sigmoid/tanh saturate — avoid in deep hidden stacks.
5. Match output activation and loss to task; prefer logit-based losses.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: ReLU](../../GLOSSARY.md#relu) | [Softmax](../../GLOSSARY.md#softmax)

---

**Next:** [Section 6.4 — Architecture Design](./section-04-architecture-design.md)



