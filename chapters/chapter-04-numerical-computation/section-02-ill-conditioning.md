# Section 4.2: Ill-Conditioning

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4.2  
> **Prerequisites:** [Chapter 02 — Linear Algebra](../chapter-02-linear-algebra/README.md); [Section 4.1](./section-01-overflow-and-underflow.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Conditioning** measures how sensitive a function's output is to small changes in its input. A **poorly conditioned** (ill-conditioned) problem amplifies input errors into large output errors — even before floating-point rounding enters the picture. Goodfellow emphasizes that ill-conditioning is an **intrinsic property** of the mathematical problem, not merely a consequence of finite precision.

For deep learning, ill-conditioning appears in Hessian spectra, covariance matrices, normal equations, and loss landscape geometry. It explains why some optimization directions converge instantly while others crawl.

---

## Conditioning as Sensitivity

Consider solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ via $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$. If $\mathbf{A}$ has [eigenvalue](../../GLOSSARY.md#eigenvalue) decomposition with eigenvalues $\lambda_i$, the **condition number** is:

$$
\kappa(\mathbf{A}) = \frac{\max_i |\lambda_i|}{\min_i |\lambda_i|}
$$
> **Readable form:** Condition number = ratio of largest to smallest eigenvalue magnitude.

Large $\kappa$ means: perturbing $\mathbf{b}$ slightly can change $\mathbf{x}$ dramatically. Matrix inversion is **ill-conditioned** when eigenvalues span many orders of magnitude.

**Analogy:** A lever with a nearly-flat fulcrum — tiny pushes at one end cause wild swings at the other.

```python
import numpy as np

def condition_number(A):
    return np.linalg.cond(A)

# Well-conditioned: identity-like
A_good = np.eye(3)
print(f"κ(I) = {condition_number(A_good):.1f}")  # 1.0

# Ill-conditioned: one tiny eigenvalue
A_bad = np.diag([1.0, 1.0, 1e-8])
print(f"κ(diag) = {condition_number(A_bad):.1e}")  # 1e8

# Random ill-conditioned matrix
A_rand = np.random.randn(5, 5)
U, s, Vt = np.linalg.svd(A_rand)
s[-1] = 1e-6  # crush smallest singular value
A_ill = U @ np.diag(s) @ Vt
print(f"κ(random ill) = {condition_number(A_ill):.2e}")
```

---

## Singular Values and the Condition Number

For general matrices, $\kappa(\mathbf{A}) = \sigma_{\max} / \sigma_{\min}$ where $\sigma_i$ are [singular values](../../GLOSSARY.md#singular-value) from [SVD](../../GLOSSARY.md#svd).

> **Readable form:** Condition number = largest singular value / smallest singular value.

This generalizes eigenvalue ratio to non-square and non-symmetric matrices — the form used in `numpy.linalg.cond`.

---

## Ill-Conditioning in Least Squares

The normal equations $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{b}$ square the condition number:

$$
\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2
$$
> **Readable form:** Forming $\mathbf{A}^\top\mathbf{A}$ doubles the condition number's exponent — avoid when possible.

**Better approaches:**
- QR decomposition
- SVD ([pseudo-inverse](../../GLOSSARY.md#pseudo-inverse))
- [Gradient descent](./section-03-gradient-based-optimization.md) (iterative, no explicit inversion)

See [Section 4.8](./section-08-linear-least-squares.md).

---

## Hessian Conditioning in Neural Networks

The **Hessian** $\mathbf{H} = \nabla^2 L(\boldsymbol{\theta})$ describes loss curvature. Its eigenvalue spectrum determines optimization difficulty:

| Eigenvalue pattern | Geometry | Optimization |
|-------------------|----------|--------------|
| Similar magnitudes | Round bowl | Fast convergence |
| Few large, many tiny | Narrow canyon | Slow progress along flat directions |
| Negative eigenvalues | Saddle point | Must escape ([Section 4.3](./section-03-gradient-based-optimization.md)) |

**Condition number of Hessian** $\kappa(\mathbf{H})$ explains why plain [gradient descent](../../GLOSSARY.md#gradient-descent) zigzags in ravines — Adam, momentum, and preconditioning adapt step sizes per direction ([Chapter 08](../chapter-08-optimization/README.md)).

```python
import torch

# 2D quadratic with ill-conditioned Hessian
# f(x,y) = 0.5*(100*x^2 + y^2) — condition number 100
def loss_fn(params):
    x, y = params[0], params[1]
    return 0.5 * (100 * x**2 + y**2)

params = torch.tensor([1.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([params], lr=0.01)

for step in range(100):
    opt.zero_grad()
    loss = loss_fn(params)
    loss.backward()
    opt.step()
    if step % 20 == 0:
        print(f"step {step}: params={params.detach().numpy()}, loss={loss.item():.4f}")
# SGD oscillates in x, crawls in y — classic ill-conditioning symptom
```

---

## Feature Scaling Prevents Ill-Conditioning

Input features on different scales produce an ill-conditioned design matrix. **Standardization** ($\mu=0$, $\sigma=1$ per feature) improves conditioning:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

# Feature 1: income in dollars; Feature 2: age in years
X = np.column_stack([
    np.random.normal(50_000, 20_000, 1000),
    np.random.normal(35, 10, 1000)
])

print(f"κ(X) before scaling: {np.linalg.cond(X):.2e}")

X_scaled = StandardScaler().fit_transform(X)
print(f"κ(X) after scaling:  {np.linalg.cond(X_scaled):.2e}")
```

---

## Connection to Poor Conditioning in Chapter 4

Goodfellow's function $f(\mathbf{x}) = \mathbf{A}^{-1}\mathbf{x}$ example: when $\kappa(\mathbf{A})$ is large, multiplying by the true inverse amplifies any error in $\mathbf{x}$. Numerical inversion adds **additional** error on top of this intrinsic sensitivity.

**Key distinction:**
- **Ill-conditioning** = problem property (intrinsic)
- **Rounding error** = computer limitation (extrinsic)

Both compound in practice.

---

## Diagnosing Ill-Conditioning

1. **Compute $\kappa(\mathbf{A})$** for design matrices / Jacobians
2. **Plot Hessian eigenvalue spectrum** (Lanczos / power iteration approximations)
3. **Watch optimization trajectories** — zigzag paths signal anisotropic curvature
4. **Compare convergence with/without feature scaling**
5. **Monitor ratio of gradient norm to loss change** — mismatch suggests bad conditioning

---

## Remedies

| Problem | Remedy |
|---------|--------|
| Ill-conditioned normal equations | QR, SVD, iterative methods |
| Unscaled features | Standardization, batch normalization |
| Hessian ravines | Momentum, Adam, natural gradient |
| Tiny eigenvalues in inversion | Regularization (ridge adds $\lambda \mathbf{I}$) |
| Extreme weight magnitudes | Weight decay, gradient clipping |

Ridge regression replaces $\mathbf{A}^\top\mathbf{A}$ with $\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I}$, improving conditioning by lifting small eigenvalues.

---

## Preconditioning and Adaptive Methods

**Preconditioning** transforms the optimization problem so the Hessian has a lower [condition number](../../GLOSSARY.md#condition-number):

$$
\tilde{\mathbf{H}} = \mathbf{P}^{-1/2} \mathbf{H} \mathbf{P}^{-1/2}
$$
> **Readable form:** Preconditioned Hessian = sandwich of original Hessian between inverse square root of preconditioner.

Adam approximates diagonal preconditioning using running averages of squared gradients — adapting step size per parameter direction. The relationship between $\kappa(\mathbf{H})$ and optimal learning rate:

$$
\eta_{\text{opt}} \propto \frac{2}{\lambda_{\max} + \lambda_{\min}}
$$
> **Readable form:** Best learning rate scales inversely with the sum of largest and smallest curvature eigenvalues.

```python
import numpy as np

eigenvalues = np.array([100.0, 50.0, 1.0, 0.01])
kappa = eigenvalues.max() / eigenvalues.min()
lr_plain = 2 / eigenvalues.max()
lr_precond = 2 / (eigenvalues.max() + eigenvalues.min())

print(f"κ = {kappa:.0f}")
print(f"Plain GD lr: {lr_plain:.4f}")
print(f"Preconditioned lr: {lr_precond:.4f}")
```

---

## Common Mistakes

1. **Blaming float precision when $\kappa = 10^{12}$** — the problem is ill-posed, not just rounding.
2. **Using normal equations for large ill-conditioned systems** — squares the condition number.
3. **Skipping feature scaling** — wastes iterations fighting scale mismatch.
4. **Using same learning rate for all parameters** — ignores Hessian anisotropy.
5. **Confusing saddle points with ill-conditioning** — related but distinct ([Section 4.3](./section-03-gradient-based-optimization.md)).

---

## Key Takeaways

1. Condition number $\kappa$ measures sensitivity to input perturbations.
2. Ill-conditioning is intrinsic to the problem — not just a numerical artifact.
3. Normal equations square $\kappa$; prefer stable decompositions.
4. Hessian eigenvalue spread controls optimization difficulty in deep learning.
5. Feature scaling and adaptive optimizers are practical responses to ill-conditioning.

---

## Reflection Questions

1. Why does $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$?
2. How does feature standardization affect the condition number of a design matrix?
3. What optimization symptom suggests an ill-conditioned Hessian?
4. How does L2 regularization improve conditioning of the normal equations?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Condition Number](../../GLOSSARY.md#condition-number)
- [Section 2.6 — Eigendecomposition](../chapter-02-linear-algebra/section-06-eigendecomposition.md)

---

**Next:** [Section 4.3 — Gradient-Based Optimization](./section-03-gradient-based-optimization.md)
