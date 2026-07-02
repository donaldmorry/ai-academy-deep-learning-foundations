# Section 4.8: Linear Least Squares

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4.5  
> **Prerequisites:** [Section 4.2](./section-02-ill-conditioning.md); [Section 4.3](./section-03-gradient-based-optimization.md); [Chapter 02](../chapter-02-linear-algebra/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Linear least squares** is the canonical optimization example in Goodfellow's Chapter 4.5 — rich enough to demonstrate normal equations, [ill-conditioning](./section-02-ill-conditioning.md), [gradient descent](../../GLOSSARY.md#gradient-descent), and the [pseudo-inverse](../../GLOSSARY.md#pseudo-inverse), yet simple enough to solve in closed form. It is the foundation of linear regression and a reference point for understanding why neural networks need iterative methods.

Given design matrix $\mathbf{X} \in \mathbb{R}^{m \times n}$ and targets $\mathbf{y} \in \mathbb{R}^m$, find $\mathbf{w}$ minimizing:

$$
L(\mathbf{w}) = \frac{1}{2}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \frac{1}{2}(\mathbf{X}\mathbf{w} - \mathbf{y})^\top(\mathbf{X}\mathbf{w} - \mathbf{y})
$$
> **Readable form:** Loss = half the squared Euclidean distance between predictions $\mathbf{X}\mathbf{w}$ and targets $\mathbf{y}$.

---

## Normal Equations (Closed-Form Solution)

Setting gradient to zero:

$$
\nabla_{\mathbf{w}} L = \mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) = \mathbf{0}
$$
> **Readable form:** Gradient = transpose of design matrix times residual = 0.

Solving (when $\mathbf{X}^\top\mathbf{X}$ is invertible):

$$
\mathbf{w}^* = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}
$$
> **Readable form:** Optimal weights = inverse of $\mathbf{X}^\top\mathbf{X}$ times $\mathbf{X}^\top\mathbf{y}$.

$(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$ is the **Moore-Penrose pseudo-inverse** $\mathbf{X}^+$ when $\mathbf{X}$ has full column rank.

```python
import numpy as np

# m=100 samples, n=3 features (with bias column)
m, n = 100, 3
X = np.column_stack([np.ones(m), np.random.randn(m, 2)])
w_true = np.array([1.0, 2.0, -1.0])
y = X @ w_true + 0.1 * np.random.randn(m)

# Normal equations
w_closed = np.linalg.solve(X.T @ X, X.T @ y)
print(f"Closed form w: {w_closed.round(4)}")
print(f"True w:        {w_true}")
```

---

## When Normal Equations Fail

Problems with the explicit approach:

1. **Singular $\mathbf{X}^\top\mathbf{X}$** — more features than independent samples, or collinear features
2. **Ill-conditioning** — $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$ ([Section 4.2](./section-02-ill-conditioning.md))
3. **Cost** — forming $\mathbf{X}^\top\mathbf{X}$ is $\mathcal{O}(mn^2)$; inversion $\mathcal{O}(n^3)$

**Better alternatives:**
- `np.linalg.lstsq` (uses SVD internally)
- QR decomposition: $\mathbf{X} = \mathbf{Q}\mathbf{R}$, solve $\mathbf{R}\mathbf{w} = \mathbf{Q}^\top\mathbf{y}$
- Iterative gradient descent for very large sparse systems

```python
import numpy as np

# lstsq handles rank-deficient case
w_lstsq, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
print(f"lstsq w: {w_lstsq.round(4)}, rank={rank}")
```

---

## Gradient Descent for Least Squares

Gradient of loss:

$$
\nabla_{\mathbf{w}} L = \mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})
$$
> **Readable form:** Gradient = design matrix transpose times residual vector.

Update:

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\, \mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})
$$
> **Readable form:** New weights = old weights − learning rate × gradient.

For least squares, gradient descent converges with appropriate $\eta$ — connects Chapter 4.3 optimization to this worked example.

```python
import numpy as np

def gd_least_squares(X, y, lr=0.01, steps=1000):
    w = np.zeros(X.shape[1])
    for step in range(steps):
        residual = X @ w - y
        grad = X.T @ residual
        w -= lr * grad
        if step % 200 == 0:
            loss = 0.5 * (residual**2).sum()
            print(f"step {step}: loss={loss:.4f}")
    return w

w_gd = gd_least_squares(X, y, lr=0.01)
print(f"GD w:     {w_gd.round(4)}")
print(f"Closed w: {w_closed.round(4)}")
```

Learning rate must satisfy $\eta < 2/\lambda_{\max}(\mathbf{X}^\top\mathbf{X})$ for convergence.

---

## Connection to MLE

If $y^{(i)} = \mathbf{w}^\top\mathbf{x}^{(i)} + \epsilon^{(i)}$ with $\epsilon \sim \mathcal{N}(0, \sigma^2)$, minimizing MSE is **maximum likelihood estimation** ([Section 3.9](../chapter-03-probability-information-theory/section-09-maximum-likelihood.md)). Least squares is not arbitrary — it is the statistically principled choice under Gaussian noise.

---

## Regularized Least Squares (Ridge)

Adding L2 penalty:

$$
L(\mathbf{w}) = \frac{1}{2}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 + \frac{\lambda}{2}\|\mathbf{w}\|^2
$$
> **Readable form:** Loss = fit error plus penalty on large weights.

Closed form:

$$
\mathbf{w}^* = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}
$$
> **Readable form:** Ridge adds $\lambda$ to diagonal of $\mathbf{X}^\top\mathbf{X}$ — improves conditioning.

```python
import numpy as np

lam = 1.0
w_ridge = np.linalg.solve(X.T @ X + lam * np.eye(n), X.T @ y)
print(f"Ridge w (λ={lam}): {w_ridge.round(4)}")
print(f"κ(X'X): {np.linalg.cond(X.T @ X):.2e}")
print(f"κ(X'X + λI): {np.linalg.cond(X.T @ X + lam*np.eye(n)):.2e}")
```

---

## PyTorch Implementation

```python
import torch
import torch.nn as nn

# PyTorch linear regression = least squares when trained to convergence
X_t = torch.tensor(X, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

model = nn.Linear(2, 1, bias=True)  # 2 features + bias handled by bias=True
optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0)

def closure():
    optimizer.zero_grad()
    pred = model(X_t[:, 1:])  # skip manual bias column
    loss = 0.5 * ((pred - y_t)**2).mean()
    loss.backward()
    return loss

optimizer.step(closure)
print(f"PyTorch w: {model.weight.detach().numpy()}, b: {model.bias.item():.4f}")
```

---

## XOR Revisited (Preview)

Goodfellow's XOR example ([Section 6.1](../chapter-06-deep-feedforward-networks/section-01-learning-xor.md)) shows linear least squares on raw inputs **fails** — the best linear model outputs 0.5 everywhere. Nonlinear features (hidden layer) make the problem linearly separable in a transformed space. Least squares is the right tool in the **right feature space**.

---

## Comparison of Solution Methods

| Method | Cost | Numerical stability | When to use |
|--------|------|---------------------|-------------|
| Normal equations | $\mathcal{O}(mn^2 + n^3)$ | Poor if $\kappa$ large | Small $n$, full rank |
| lstsq / SVD | $\mathcal{O}(mn^2)$ | Excellent | Default for dense |
| QR | $\mathcal{O}(mn^2)$ | Good | Medium scale |
| Gradient descent | $\mathcal{O}(kmn)$ per $k$ steps | Good with tuning | Huge $m$, online |
| Pseudo-inverse | Via SVD | Excellent | Rank-deficient |

---

## Common Mistakes

1. **Using normal equations with collinear features** — singular matrix.
2. **Forgetting bias term** — model forced through origin incorrectly.
3. **Not scaling features** — ill-conditioned $\mathbf{X}^\top\mathbf{X}$, slow GD.
4. **Learning rate too large in GD** — divergence.
5. **Expecting linear model to solve XOR** — need nonlinear features.

---

## Key Takeaways

1. Least squares minimizes $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ — closed form via normal equations.
2. Normal equations square the condition number — prefer SVD/lstsq when ill-conditioned.
3. Gradient descent on least squares connects optimization theory to practice.
4. Ridge regularization improves conditioning and corresponds to Gaussian prior (MAP).
5. MSE on linear model = Gaussian MLE — statistically principled.

---

## Reflection Questions

1. Derive the normal equations by setting $\nabla_{\mathbf{w}} L = 0$.
2. Why does $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$?
3. How does ridge regression relate to MAP with a Gaussian prior?
4. Why does linear least squares fail on XOR in the original input space?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Pseudo-inverse](../../GLOSSARY.md#pseudo-inverse)
- [Section 2.8 — Pseudo-inverse and PCA](../chapter-02-linear-algebra/section-08-pseudo-inverse-and-principal-components.md)

---

**Next:** [Lab 04 — Numerical Stability Challenge](./section-lab-04-numerical-computation.md) | [Chapter 05 — Machine Learning Basics](../chapter-05-machine-learning-basics/README.md)



