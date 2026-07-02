# Section 4.3: Gradient-Based Optimization

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4.3  
> **Prerequisites:** [Section 4.2](./section-02-ill-conditioning.md); calculus review  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Nearly every deep learning algorithm involves **optimization** — adjusting parameters $\boldsymbol{\theta}$ to minimize a **loss function** $L(\boldsymbol{\theta})$ (also called cost, objective, or error function). Goodfellow's Chapter 4.3 reviews the calculus foundations: derivatives, gradients, critical points, and why first-order methods ([gradient descent](../../GLOSSARY.md#gradient-descent)) dominate neural network training.

We minimize $L$; maximizing a reward is equivalent to minimizing its negative.

---

## Derivatives and the Direction of Steepest Descent

For scalar function $f(x)$, the **derivative** $f'(x) = \frac{df}{dx}$ gives the slope at $x$. Small step $\epsilon$:

$$
f(x + \epsilon) \approx f(x) + \epsilon f'(x)
$$
> **Readable form:** New value ≈ old value + step size × slope.

To **decrease** $f$, move opposite to the derivative: $x \leftarrow x - \epsilon\, \mathrm{sign}(f'(x))$ for small $\epsilon > 0$. This is **gradient descent** (Cauchy, 1847).

For multivariate $f(\boldsymbol{\theta})$, the **gradient** $\nabla_{\boldsymbol{\theta}} f$ points uphill; $-\nabla_{\boldsymbol{\theta}} f$ points downhill:

$$
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\, \nabla_{\boldsymbol{\theta}} L(\boldsymbol{\theta})
$$
> **Readable form:** Update parameters = old parameters − learning rate × gradient of loss.

$\eta$ is the **learning rate** — step size controlling convergence speed and stability.

```python
import numpy as np

def gradient_descent_1d(f, df, x0, lr=0.1, steps=50):
    x = x0
    for _ in range(steps):
        x = x - lr * df(x)
    return x

# Minimize f(x) = 0.5 * x^2
f = lambda x: 0.5 * x**2
df = lambda x: x
result = gradient_descent_1d(f, df, x0=5.0, lr=0.5)
print(f"Minimum at x ≈ {result:.6f}")  # ≈ 0
```

---

## Critical Points

Where $\nabla L = \mathbf{0}$, the gradient provides no descent direction. These **critical points** (or **stationary points**) include:

| Type | Description | $f$ vs neighbors |
|------|-------------|------------------|
| **Local minimum** | Bowl bottom | Lower than all nearby |
| **Local maximum** | Hilltop | Higher than all nearby |
| **Saddle point** | Mountain pass | Lower in some directions, higher in others |

> **Analogy:** Saddle point = sitting on a horse saddle — you slide down front/back but up left/right.

In high dimensions, saddle points vastly outnumber local minima — most "stuck" training is near saddles, not true minima. [SGD](../../GLOSSARY.md#stochastic-gradient-descent) noise helps escape ([Section 5.9](../chapter-05-machine-learning-basics/section-09-stochastic-gradient-descent.md)).

---

## Gradient Descent in Multiple Dimensions

```python
import torch

# f(x, y) = x^2 + 2*y^2 — bowl with different curvatures
params = torch.tensor([3.0, 3.0], requires_grad=True)
optimizer = torch.optim.SGD([params], lr=0.3)

for step in range(30):
    optimizer.zero_grad()
    loss = params[0]**2 + 2 * params[1]**2
    loss.backward()
    optimizer.step()

print(f"Converged to: {params.detach().numpy()}")  # ≈ [0, 0]
```

Ill-conditioned bowls ([Section 4.2](./section-02-ill-conditioning.md)) cause zigzag paths — motivation for momentum and Adam.

---

## Beyond First Order: Jacobian and Hessian

**Jacobian** $\mathbf{J} \in \mathbb{R}^{m \times n}$: matrix of first partial derivatives for vector-valued $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$:

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}
$$
> **Readable form:** Jacobian entry = how much output $i$ changes w.r.t. input $j$.

**Hessian** $\mathbf{H} \in \mathbb{R}^{n \times n}$: matrix of second partial derivatives for scalar $f$:

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}
$$
> **Readable form:** Hessian entry = curvature of $f$ in the $(i,j)$ direction pair.

Newton's method uses $\mathbf{H}^{-1}\nabla f$ for faster convergence but costs $\mathcal{O}(n^3)$ per step — impractical for millions of parameters. See [Section 4.6](./section-06-jacobian-and-hessian-computation.md).

---

## Local vs Global Minima

A **global minimum** achieves the lowest $L$ over all $\boldsymbol{\theta}$. A **local minimum** is lowest only in a neighborhood. Non-convex neural network losses have many local minima and saddle points.

Empirical evidence (modern networks, large datasets): many local minima have similar **training loss**, and SGD often finds solutions that **generalize** well — the global minimum is not always necessary for good test performance.

---

## Constrained vs Unconstrained Optimization

Most neural network training is **unconstrained** — $\boldsymbol{\theta} \in \mathbb{R}^n$ freely. Constraints appear in:

- Weight normalization / projection onto spheres
- Adversarial perturbation budgets ($\|\boldsymbol{\delta}\| \leq \epsilon$)
- Fairness constraints on predictions

[Section 4.4](./section-04-constrained-optimization.md) covers Lagrange multipliers and KKT conditions.

---

## Learning Rate Selection

| $\eta$ too small | $\eta$ too large |
|------------------|------------------|
| Slow convergence | Oscillation / divergence |
| Precise but costly | Overshoots minimum |
| Safe | Loss spikes, NaN |

**Practical strategy:** learning rate warmup, decay schedules, cyclical rates, and automated search ([Chapter 08](../chapter-08-optimization/README.md)).

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

for epoch in range(100):
    # ... training step ...
    scheduler.step()
    if epoch in [0, 30, 60, 90]:
        print(f"Epoch {epoch}: lr = {scheduler.get_last_lr()[0]:.4f}")
```

---

## Gradient Descent Variants Preview

| Method | Update rule | Key idea |
|--------|-------------|----------|
| Batch GD | Full dataset gradient | Low noise, expensive |
| SGD | Mini-batch gradient | Noisy, fast ([Section 5.9](../chapter-05-machine-learning-basics/section-09-stochastic-gradient-descent.md)) |
| Momentum | Exponential average of gradients | Accelerates in ravines |
| Adam | Adaptive per-parameter rates | Default for many tasks |

All are first-order — use gradient only, not Hessian.

---

## Connection to Backpropagation

[Gradient descent](../../GLOSSARY.md#gradient-descent) needs $\nabla_{\boldsymbol{\theta}} L$. [Backpropagation](../chapter-06-deep-feedforward-networks/section-05-backpropagation-derivation.md) computes this efficiently via the chain rule through the computational graph ([Section 6.2](../chapter-06-deep-feedforward-networks/section-02-gradient-based-learning.md)).

Optimization (this section) + differentiation (Chapter 06) = trainable deep networks.

---

## Common Mistakes

1. **Using too large a learning rate** — first debugging step when loss diverges.
2. **Confusing local minima with saddle points** — most high-D critical points are saddles.
3. **Expecting gradient descent to find global minimum** — not required for good generalization.
4. **Ignoring batch size interaction with learning rate** — larger batches often need larger $\eta$.
5. **Applying Newton's method naively at deep learning scale** — Hessian is too large.

---

## Key Takeaways

1. Optimization minimizes loss by following the negative gradient.
2. Critical points ($\nabla L = 0$) include minima, maxima, and saddle points.
3. High-dimensional landscapes are dominated by saddle points, not local minima.
4. Jacobian and Hessian generalize derivatives to vector functions and curvature.
5. First-order methods scale to millions of parameters; second-order methods rarely do.

---

## Reflection Questions

1. Why does gradient descent move opposite to the gradient?
2. What is a saddle point and why is it common in high dimensions?
3. Why is the Hessian impractical for optimizing ResNet-scale models?
4. How does learning rate interact with ill-conditioned loss landscapes?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Gradient Descent](../../GLOSSARY.md#gradient-descent)
- Cauchy, A. (1847). Méthode générale pour la résolution des systèmes d'équations simultanées.

---

**Next:** [Section 4.4 — Constrained Optimization](./section-04-constrained-optimization.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
