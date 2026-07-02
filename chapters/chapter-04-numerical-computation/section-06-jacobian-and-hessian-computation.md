# Section 4.6: Jacobian and Hessian Computation

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4.3.1  
> **Prerequisites:** [Section 4.3](./section-03-gradient-based-optimization.md); [Chapter 02](../chapter-02-linear-algebra/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

First-order optimization uses the **gradient** — a vector of partial derivatives. Second-order methods and sensitivity analysis need the **Jacobian** (derivatives of vector outputs) and **Hessian** (second derivatives of scalar outputs). Goodfellow Section 4.3.1 explains what these matrices contain, their computational cost, and why automatic differentiation ([backpropagation](../chapter-06-deep-feedforward-networks/section-05-backpropagation-derivation.md)) computes gradients efficiently but full Hessians remain prohibitive at deep learning scale.

---

## The Jacobian Matrix

For $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ with components $f_1, \ldots, f_m$:

$$
\mathbf{J} = \frac{\partial \mathbf{f}}{\partial \mathbf{x}} \in \mathbb{R}^{m \times n}, \quad J_{ij} = \frac{\partial f_i}{\partial x_j}
$$
> **Readable form:** Jacobian row $i$ = gradient of output $i$ w.r.t. all inputs; column $j$ = how all outputs change w.r.t. input $j$.

**Special case:** gradient of scalar $f: \mathbb{R}^n \to \mathbb{R}$ is the Jacobian transposed — a row vector $\nabla f^\top$.

**Chain rule in matrix form:** If $\mathbf{h} = \mathbf{g}(\mathbf{f}(\mathbf{x}))$:

$$
\frac{\partial \mathbf{h}}{\partial \mathbf{x}} = \frac{\partial \mathbf{h}}{\partial \mathbf{f}} \frac{\partial \mathbf{f}}{\partial \mathbf{x}}
$$
> **Readable form:** Jacobian of composition = Jacobian of outer function × Jacobian of inner function.

```python
import torch

def f(x):
    """R^2 -> R^2"""
    return torch.stack([x[0]**2 + x[1], x[0] * x[1]])

x = torch.tensor([1.0, 2.0], requires_grad=True)
y = f(x)

# Full Jacobian via autograd
jacobian = torch.zeros(2, 2)
for i in range(2):
    grad = torch.autograd.grad(y[i], x, retain_graph=True)[0]
    jacobian[i] = grad

print("Jacobian:\n", jacobian)
# [[2*x0, 1], [x1, x0]] at [1,2] = [[2,1],[2,1]]
```

---

## The Hessian Matrix

For scalar $f: \mathbb{R}^n \to \mathbb{R}$:

$$
\mathbf{H}_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}
$$
> **Readable form:** Hessian entry = second partial derivative; measures curvature in direction $(i,j)$.

Symmetric when $f$ is twice continuously differentiable: $H_{ij} = H_{ji}$.

**Taylor expansion** to second order:

$$
f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f + \frac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H} \boldsymbol{\epsilon}
$$
> **Readable form:** Function value ≈ current + linear term + quadratic curvature correction.

**Newton's method** update: $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f$ — converges fast near minimum but requires $\mathbf{H}$.

---

## Computational Cost

| Object | Size | Naive computation |
|--------|------|-------------------|
| Gradient of scalar $f$ | $n$ | $\mathcal{O}(n)$ via backprop |
| Jacobian $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $m \times n$ | $m$ backward passes |
| Hessian of scalar $f$ | $n \times n$ | $n$ backward passes or $\mathcal{O}(n^2)$ |

For $n = 10^7$ parameters (moderate network), storing Hessian needs $\mathcal{O}(10^{14})$ entries — impossible. Even computing **Hessian-vector products** $\mathbf{H}\mathbf{v}$ in $\mathcal{O}(n)$ via two backprops is the practical limit.

```python
import torch

def hvp(f, x, v):
    """Hessian-vector product without forming H."""
    grad = torch.autograd.grad(f(x), x, create_graph=True)[0]
    Hv = torch.autograd.grad(grad @ v, x)[0]
    return Hv

x = torch.tensor([1.0, 2.0], requires_grad=True)
f = lambda x: 0.5 * (x[0]**2 + 3*x[1]**2)  # H = diag(1, 3)
v = torch.tensor([1.0, 1.0])

result = hvp(f, x, v)
print(f"H @ v = {result.detach().numpy()}")  # [1, 3]
```

---

## Jacobian in Normalizing Flows

Generative **normalizing flows** ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)) transform samples via invertible $\mathbf{f}$. Change of variables requires log-determinant of Jacobian:

$$
\log p(\mathbf{x}) = \log p(\mathbf{z}) + \log\left|\det\frac{\partial \mathbf{f}}{\partial \mathbf{z}}\right|
$$
> **Readable form:** Log-density of output = log-density of input + log absolute Jacobian determinant.

Architectures restrict $\mathbf{f}$ so $\det \mathbf{J}$ is tractable (triangular, coupling layers).

---

## Diagonal and Block-Diagonal Approximations

Practical second-order methods approximate $\mathbf{H}$:

| Approximation | Storage | Used in |
|---------------|---------|---------|
| Diagonal | $\mathcal{O}(n)$ | Adam (Fisher diagonal) |
| Block-diagonal (per layer) | $\mathcal{O}(\sum n_l^2)$ | K-FAC |
| Low-rank | $\mathcal{O}(nk)$ | L-BFGS |
| Hessian-vector only | $\mathcal{O}(n)$ | Lanczos eigenvalue estimates |

---

## PyTorch Autograd for Jacobians and Hessians

```python
import torch

# torch.func (PyTorch 2.0+) for functional Jacobians
try:
    from torch.func import jacrev, hessian

    def f2(x):
        return x[0]**3 + x[0]*x[1]**2

    x = torch.tensor([1.0, 2.0])
    H = hessian(f2)(x)
    print("Hessian via torch.func:\n", H)
except ImportError:
    print("torch.func not available — use hvp pattern above")
```

For neural networks, `torch.autograd.grad` with `create_graph=True` enables higher-order derivatives for meta-learning and certain regularizers.

---

## Connection to Backpropagation

[Backpropagation](../chapter-06-deep-feedforward-networks/section-05-backpropagation-derivation.md) is **reverse-mode automatic differentiation** — one backward pass computes the gradient of a scalar loss w.r.t. all parameters in $\mathcal{O}(n)$ time. It does **not** compute the full Jacobian of the network (which would be huge) but efficiently accumulates the gradient via the chain rule.

Forward-mode AD computes Jacobian-vector products in $\mathcal{O}(n)$ — useful when $m \ll n$.

---

## Fisher Information Matrix

For probabilistic models, the **Fisher information** relates to the Hessian of negative log-likelihood:

$$
\mathcal{I}(\boldsymbol{\theta}) = \mathbb{E}\left[\nabla_{\boldsymbol{\theta}} \log p(x; \boldsymbol{\theta})\, \nabla_{\boldsymbol{\theta}} \log p(x; \boldsymbol{\theta})^\top\right]
$$
> **Readable form:** Fisher matrix = expected outer product of score function gradients.

Under correct specification, $\mathcal{I}(\boldsymbol{\theta}) = -\mathbb{E}[\mathbf{H}]$ — the expected Hessian of NLL. Adam's second moment estimate approximates the diagonal Fisher, adapting learning rates per parameter.

```python
import torch

# Empirical Fisher diagonal via squared gradients
model = torch.nn.Linear(10, 2)
x = torch.randn(32, 10)
y = torch.randint(0, 2, (32,))

fisher_diag = torch.zeros_like(model.weight)
for _ in range(100):
    model.zero_grad()
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    fisher_diag += model.weight.grad ** 2
fisher_diag /= 100
print(f"Fisher diagonal mean: {fisher_diag.mean():.4f}")
```

---

## Gradient Checkpointing Tradeoff

Storing all activations for backprop costs $\mathcal{O}(L \cdot \text{batch} \cdot \text{width})$ memory. **Gradient checkpointing** recomputes activations during backward pass:

| Strategy | Memory | Compute |
|----------|--------|---------|
| Store all activations | $\mathcal{O}(L)$ | 1× forward |
| Checkpoint every $k$ layers | $\mathcal{O}(L/k)$ | ~$(1 + L/k)$× forward |

Enables training deeper models on limited GPU memory at the cost of ~33% extra compute — standard in large transformer training.

---

## Common Mistakes

1. **Attempting to store full Hessian** for large networks — memory explosion.
2. **Confusing Jacobian dimensions** — $\mathbb{R}^{m \times n}$ not $\mathbb{R}^{n \times m}$ for $\mathbb{R}^n \to \mathbb{R}^m$.
3. **Using Newton's method without regularization** — $\mathbf{H}$ may be indefinite at saddles.
4. **Forgetting `retain_graph=True`** when computing multiple rows of Jacobian.
5. **Ignoring symmetry** when only upper triangle of Hessian needed.

---

## Key Takeaways

1. Jacobian generalizes gradient to vector-valued functions; Hessian captures curvature.
2. Full Hessian is $\mathcal{O}(n^2)$ storage — infeasible for deep networks.
3. Hessian-vector products cost $\mathcal{O}(n)$ via two backprop passes.
4. Normalizing flows need tractable Jacobian determinants.
5. Backpropagation is reverse-mode AD — efficient gradient, not full Jacobian.

---

## Reflection Questions

1. How many backward passes are needed for an $m \times n$ Jacobian?
2. Why is Newton's method impractical for ResNet-scale parameter counts?
3. What role does the Jacobian determinant play in flow-based generative models?
4. How does a Hessian-vector product avoid forming the full Hessian?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Section 4.3.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Baydin, A. G., et al. (2018). Automatic differentiation in machine learning: a survey. *JMLR*.
- [Section 6.5 — Backpropagation Derivation](../chapter-06-deep-feedforward-networks/section-05-backpropagation-derivation.md)

---

**Next:** [Section 4.7 — Debugging Numerical Issues](./section-07-debugging-numerical-issues.md)
