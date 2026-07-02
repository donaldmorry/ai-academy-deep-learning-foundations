# Section 6.5: Backpropagation Derivation

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6.5  
> **Prerequisites:** [Section 6.2](./section-02-gradient-based-learning.md); [Section 4.6](../chapter-04-numerical-computation/section-06-jacobian-and-hessian-computation.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**[Backpropagation](../../GLOSSARY.md#backpropagation)** computes gradients of a scalar loss w.r.t. all parameters in one backward pass through the computational graph. Goodfellow Chapter 6.5 derives it via the **chain rule**, introducing **vector-Jacobian products (VJP)** as the primitive operation — the pattern PyTorch autograd implements automatically.

Understanding the derivation lets you debug custom layers, implement gradients from scratch, and verify autograd with [gradient checks](../chapter-04-numerical-computation/section-07-debugging-numerical-issues.md).

---

## Setup: Layered Network

Three-layer network (vectorized):

$$
\mathbf{z}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}, \quad \mathbf{h}^{(1)} = g(\mathbf{z}^{(1)})
\mathbf{z}^{(2)} = \mathbf{W}^{(2)}\mathbf{h}^{(1)} + \mathbf{b}^{(2)}, \quad \hat{\mathbf{y}} = \mathbf{z}^{(2)}
L = \mathcal{L}(\hat{\mathbf{y}}, \mathbf{y})
$$
> **Readable form:** The network computes first-layer preactivation, hidden activation, second-layer output, then loss against the target.

Goal: $\frac{\partial L}{\partial \mathbf{W}^{(1)}}$, $\frac{\partial L}{\partial \mathbf{b}^{(1)}}$, and similarly for layer 2.

---

## Backward Pass: Output Layer

Define **error signal** $\boldsymbol{\delta}^{(2)} = \frac{\partial L}{\partial \mathbf{z}^{(2)}}$.

For MSE $L = \frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$:

$$
\boldsymbol{\delta}^{(2)} = \hat{\mathbf{y}} - \mathbf{y}
$$
> **Readable form:** Output layer error = prediction minus target.

Gradients:

$$
\frac{\partial L}{\partial \mathbf{W}^{(2)}} = \boldsymbol{\delta}^{(2)} {\mathbf{h}^{(1)}}^\top, \quad \frac{\partial L}{\partial \mathbf{b}^{(2)}} = \boldsymbol{\delta}^{(2)}
$$
> **Readable form:** Weight gradient = outer product of error and previous activation; bias gradient = error.

---

## Backward Pass: Hidden Layer

Chain rule through activation and affine:

$$
\boldsymbol{\delta}^{(1)} = \left(\mathbf{W}^{(2)}\right)^\top \boldsymbol{\delta}^{(2)} \odot g'(\mathbf{z}^{(1)})
$$
> **Readable form:** Hidden error = transposed weight matrix times output error, element-wise multiplied by activation derivative.

$\odot$ is element-wise (Hadamard) product. For ReLU: $g'(z) = \mathbb{1}[z > 0]$.

$$
\frac{\partial L}{\partial \mathbf{W}^{(1)}} = \boldsymbol{\delta}^{(1)} \mathbf{x}^\top, \quad \frac{\partial L}{\partial \mathbf{b}^{(1)}} = \boldsymbol{\delta}^{(1)}
$$
> **Readable form:** This derivative measures local sensitivity: a larger magnitude means the output changes more for a small input change.

---

## Vector-Jacobian Product (VJP)

General node: $\mathbf{z} = f(\mathbf{x})$. Given upstream gradient $\frac{\partial L}{\partial \mathbf{z}}$:

$$
\frac{\partial L}{\partial \mathbf{x}} = \left(\frac{\partial \mathbf{z}}{\partial \mathbf{x}}\right)^\top \frac{\partial L}{\partial \mathbf{z}} = \text{VJP}(f, \mathbf{x}, \frac{\partial L}{\partial \mathbf{z}})
$$
> **Readable form:** Input gradient = Jacobian transpose times output gradient.

Backprop = recursive VJP application from loss to inputs.

---

## ReLU Gradient

$$
\frac{\partial \text{ReLU}(z_i)}{\partial z_i} = \begin{cases} 1 & z_i > 0 \\ 0 & z_i \leq 0 \end{cases}
$$
> **Readable form:** ReLU passes gradient through if input was positive; blocks if non-positive.

Subgradient at 0 conventionally set to 0.

---

## Full NumPy Backprop Sketch

```python
import numpy as np

def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

# Forward
x = np.array([0.5, -0.3])
W1 = np.random.randn(3, 2) * 0.1
b1 = np.zeros(3)
z1 = W1 @ x + b1
h1 = relu(z1)

W2 = np.random.randn(1, 3) * 0.1
b2 = np.zeros(1)
y_hat = W2 @ h1 + b2
y = np.array([1.0])

# Backward (MSE)
delta2 = y_hat - y
dW2 = delta2.reshape(-1, 1) @ h1.reshape(1, -1)
db2 = delta2

delta1 = (W2.T @ delta2) * relu_grad(z1)
dW1 = delta1.reshape(-1, 1) @ x.reshape(1, -1)
db1 = delta1

print(f"dW2 shape: {dW2.shape}, dW1 shape: {dW1.shape}")
```

---

## Computational Complexity

One forward + one backward pass: $\mathcal{O}(\text{# parameters})$ — same order as forward. Computing gradient for each parameter independently would be $\mathcal{O}(n \times \text{# params})$.

This efficiency made deep learning tractable — Rumelhart et al. (1986).

---

## General Computational Graphs

Modern frameworks handle arbitrary DAGs (branching, skip connections). Backprop applies topologically from loss node:

1. Topological sort nodes
2. Forward: store values
3. Reverse: apply VJP at each node

ResNet skip connections add paths where gradients flow directly — mitigates vanishing gradients.

---

## Cross-Entropy + Softmax: Combined Gradient Derivation

For one-hot target with true class $t$, combined loss gradient at logits:

$$
\frac{\partial L}{\partial z_i} = \text{softmax}(\mathbf{z})_i - \mathbb{1}[i = t]
$$
> **Readable form:** Logit gradient = predicted probability minus indicator of true class.

Derive by chain rule: $L = -z_t + \log\sum_j e^{z_j}$. Then $\partial L / \partial z_i = -\mathbb{1}[i=t] + e^{z_i}/\sum_j e^{z_j}$.

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.5]], requires_grad=True)
target = torch.tensor([0])

loss = F.cross_entropy(logits, target)
loss.backward()

probs = F.softmax(logits.detach(), dim=-1)
manual_grad = probs.clone()
manual_grad[0, 0] -= 1.0
print(f"Autograd:  {logits.grad}")
print(f"Manual:    {manual_grad}")
```

This cancellation of softmax and log derivatives is why frameworks fuse them — numerically stable and algebraically simple.

---

## Gradient Check for Manual Backprop

Verify NumPy backprop against finite differences:

```python
import numpy as np

def mse_loss(y_hat, y):
    return 0.5 * np.sum((y_hat - y)**2)

eps = 1e-5
# After computing dW1, dW2 analytically via backprop:
# numerical_dW1[i,j] ≈ (loss(W1+eps*E_ij) - loss(W1-eps*E_ij)) / (2*eps)
# Assert np.allclose(analytical_dW1, numerical_dW1, atol=1e-4)
```

Always gradient-check custom layers before deploying — a transposed weight matrix silently trains the wrong model.

---

## Common Mistakes

1. **Wrong shape in outer products** — $\delta \mathbf{h}^\top$ not $\mathbf{h} \delta^\top$ for standard weight layout.
2. **Forgetting activation derivative** — $\delta$ must pass through $g'$.
3. **Transposing weight matrix incorrectly** — $\mathbf{W}^\top$ for backprop to previous layer.
4. **Not storing pre-activation $z$ for ReLU mask** — need $z$, not $h$, for $g'$.
5. **Assuming manual backprop matches autograd without testing** — always gradient check custom layers.

---

## Key Takeaways

1. Backprop = chain rule organized as backward VJP through the graph.
2. Output layer: $\delta = \hat{y} - y$ for MSE; varies for other losses.
3. Hidden layer: $\delta^{(l)} = (W^{(l+1)})^\top \delta^{(l+1)} \odot g'(z^{(l)})$.
4. Weight gradient: outer product of $\delta$ and input activation.
5. One backward pass computes all gradients in $\mathcal{O}(\#\text{params})$ time.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Backpropagation](../../GLOSSARY.md#backpropagation)
- [Section 6.8 — Implementation from Scratch](./section-08-implementation-from-scratch.md)

---

**Next:** [Section 6.6 — Universal Approximation](./section-06-universal-approximation.md)

