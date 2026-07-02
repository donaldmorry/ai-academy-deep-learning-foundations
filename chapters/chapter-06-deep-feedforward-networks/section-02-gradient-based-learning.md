# Section 6.2: Gradient-Based Learning

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6.2  
> **Prerequisites:** [Section 6.1](./section-01-learning-xor.md); [Section 4.3](../chapter-04-numerical-computation/section-03-gradient-based-optimization.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Deep networks are **computational graphs** — directed acyclic graphs where nodes are operations (matrix multiply, activation, loss) and edges carry tensors. **[Gradient-based learning](../../GLOSSARY.md#gradient-descent)** computes $\nabla_{\boldsymbol{\theta}} L$ via the **chain rule**, flowing gradients backward from loss to parameters. Goodfellow Chapter 6.2 contrasts **symbolic differentiation**, **numerical differentiation**, and **automatic differentiation** — the engine behind PyTorch and TensorFlow.

---

## Computational Graphs

A feedforward network unrolls into a graph:

```
x → Linear → ReLU → Linear → Softmax → CrossEntropy → L
         W1,b1        W2,b2
```

Each node implements a local function. The full mapping $\mathbf{x} \mapsto L$ composes these functions.

**Forward pass:** compute activations layer by layer, store intermediates for backward pass.

**Backward pass:** apply chain rule from $L$ back to each parameter.

---

## Chain Rule in Networks

If $L$ depends on $\mathbf{h}$ which depends on $\mathbf{x}$:

$$
\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{h}} \frac{\partial \mathbf{h}}{\partial \mathbf{x}}
$$
> **Readable form:** Gradient w.r.t. input = gradient w.r.t. output × local Jacobian.

For scalar loss and vector parameters, accumulate:

$$
\frac{\partial L}{\partial W_{ij}} = \sum_{\text{paths}} \frac{\partial L}{\partial \text{node}} \frac{\partial \text{node}}{\partial W_{ij}}
$$
> **Readable form:** This derivative measures local sensitivity: a larger magnitude means the output changes more for a small input change.

[Backpropagation](./section-05-backpropagation-derivation.md) organizes this efficiently — one backward pass, not one pass per parameter.

---

## Symbolic vs Numerical vs Automatic Differentiation

| Method | How | Pros | Cons |
|--------|-----|------|------|
| **Symbolic** | Algebra on expressions | Exact formulas | Expression swell |
| **Numerical** | Finite differences | Easy to implement | Slow, inaccurate |
| **Automatic (AD)** | Chain rule on graph | Exact, efficient | Requires graph |

**Automatic differentiation** has two modes:
- **Forward mode:** good for few outputs, many inputs
- **Reverse mode (backprop):** good for one scalar loss, many parameters — deep learning default

```python
import torch

# PyTorch AD: define graph, call backward
x = torch.tensor(2.0, requires_grad=True)
y = x**3 + 2*x
y.backward()
print(f"dy/dx at x=2: {x.grad.item()}")  # 3*4+2 = 14
```

---

## Design Patterns for Differentiable Programs

Goodfellow emphasizes structuring code so every operation is differentiable (or has defined subgradient):

1. **Modular layers** — each implements `forward()` and local gradient
2. **Loss at the end** — single scalar output for reverse-mode AD
3. **Avoid discrete operations** — `argmax`, `round` have zero gradient (use soft approximations)
4. **Detach when needed** — `tensor.detach()` stops gradient flow (target networks, GANs)

---

## Example: Manual Graph for Affine + ReLU

```python
import torch

# Forward
x = torch.randn(4, 3, requires_grad=False)
W = torch.randn(3, 5, requires_grad=True)
b = torch.zeros(5, requires_grad=True)

z = x @ W + b       # affine
h = torch.relu(z)   # ReLU
loss = h.sum()      # dummy scalar loss

# Reverse (PyTorch AD)
loss.backward()
print(f"dL/dW shape: {W.grad.shape}")  # (3, 5)
print(f"dL/db shape: {b.grad.shape}")  # (5,)
```

---

## Gradients for Training

Full training combines graph, loss, and optimizer:

$$
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} L
$$
> **Readable form:** Parameters updated opposite to loss gradient.

```python
import torch.nn as nn
import torch.optim as optim

model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
optimizer = optim.SGD(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

for x_batch, y_batch in train_loader:
    optimizer.zero_grad()
    loss = criterion(model(x_batch), y_batch)
    loss.backward()      # reverse-mode AD
    optimizer.step()     # parameter update
```

---

## Non-Differentiable Points

ReLU is non-differentiable at 0 — use **subgradient** 0 or 1. Max-pooling passes gradient to the max position only. These choices are well-established and work in practice.

---

## Common Mistakes

1. **Forgetting `requires_grad=True`** on parameters — no gradients computed.
2. **Not calling `zero_grad()`** — gradients accumulate.
3. **Using `.data` or in-place ops** that break the graph — prefer `with torch.no_grad()`.
4. **Differentiating through discrete sampling** — need REINFORCE or continuous relaxation.
5. **Building graph in eval mode incorrectly** — affects batch norm, dropout.

---

## Key Takeaways

1. Neural networks are computational graphs; training = chain rule on the graph.
2. Reverse-mode AD (backprop) efficiently computes all parameter gradients at once.
3. PyTorch autograd implements reverse-mode AD automatically.
4. Structure code in differentiable chapters with scalar loss at the end.
5. Symbolic and numerical differentiation are alternatives but AD dominates deep learning.

---

## Finite-Difference Gradient Check

Verify autograd against numerical approximation:

$$
\frac{\partial f}{\partial x_i} \approx \frac{f(\mathbf{x} + \epsilon \mathbf{e}_i) - f(\mathbf{x} - \epsilon \mathbf{e}_i)}{2\epsilon}
$$
> **Readable form:** Partial derivative ≈ symmetric difference of function values divided by $2\epsilon$.

```python
import torch

def grad_check(f, x, eps=1e-4):
  x = x.detach().clone().requires_grad_(True)
  analytical = torch.autograd.grad(f(x), x)[0]

  numerical = torch.zeros_like(x)
  for i in range(x.numel()):
      e = torch.zeros_like(x)
      e.view(-1)[i] = 1.0
      f_plus = f(x + eps * e)
      f_minus = f(x - eps * e)
      numerical.view(-1)[i] = (f_plus - f_minus) / (2 * eps)

  rel_error = (analytical - numerical).abs() / (analytical.abs() + numerical.abs() + 1e-8)
  return rel_error.max().item()

x = torch.randn(3, requires_grad=True)
err = grad_check(lambda x: (x**3).sum(), x)
print(f"Max relative error: {err:.2e}")  # should be < 1e-4
```

Run this on custom layers before trusting manual backprop ([Section 4.7](../chapter-04-numerical-computation/section-07-debugging-numerical-issues.md)).

---

## Per-Parameter Gradients with `autograd.grad`

When you need gradients w.r.t. specific tensors without accumulating in `.grad`:

```python
import torch

W = torch.randn(3, 4, requires_grad=True)
b = torch.zeros(4, requires_grad=True)
x = torch.randn(2, 3)

h = torch.relu(x @ W + b)
loss = h.sum()

grad_W, grad_b = torch.autograd.grad(loss, [W, b])
print(f"dL/dW shape: {grad_W.shape}, dL/db shape: {grad_b.shape}")
```

`retain_graph=True` keeps the graph alive for multiple backward calls — needed when computing Jacobian rows.

---

## Reflection Questions

1. Why is reverse-mode AD preferred over forward-mode for neural network training?
2. What operations break differentiability and how are subgradients used?
3. When would you detach a tensor from the computation graph?
4. How does a computational graph differ from the network architecture diagram?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 6.5 — Backpropagation Derivation](./section-05-backpropagation-derivation.md)

---

**Next:** [Section 6.3 — Hidden Units](./section-03-hidden-units.md)
