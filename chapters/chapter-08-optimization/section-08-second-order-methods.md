# Section 8.8: Second-Order Methods

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.6-8.7  
> **Prerequisites:** [Section 8.7](./section-07-batch-normalization.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Beyond First-Order Steps

[Gradient descent](../../GLOSSARY.md#gradient-descent) uses only the **slope** of the loss landscape. **Second-order methods** also use **curvature** - how the slope changes - to take smarter steps. Goodfellow presents Newton's method and quasi-Newton variants (L-BFGS) as powerful tools that, unfortunately, rarely scale to modern deep networks with millions of parameters.

Analogy: first-order methods are like walking downhill using only the direction of steepest descent. Second-order methods also estimate whether the valley is narrow (step carefully across) or flat (take a long stride).

---

## Newton's Method

For scalar loss $L(\theta)$, Newton's update is:

$$
\theta_{t+1} = \theta_t - H^{-1} \nabla L(\theta_t)
$$
> **Readable form:** New parameters = old minus inverse Hessian times gradient.

For vector parameters, $\mathbf{H}$ is the **Hessian matrix** of second partial derivatives:

$$
H_{i,j} = \frac{\partial^2 L}{\partial \theta_i \partial \theta_j}
$$
> **Readable form:** Entry (i,j) measures how gradient component i changes when moving along dimension j.

**Why it helps:** Near a minimum, the loss is locally quadratic. Newton's step lands at the minimum in **one iteration** for a true quadratic - far faster than gradient descent's zigzag in ill-conditioned valleys ([Chapter 04](../chapter-04-numerical-computation/section-02-ill-conditioning.md)).

**Why it fails at scale:**

| Issue | Magnitude for $n = 10^7$ params |
|-------|-----------------------------------|
| Store $\mathbf{H}$ | $10^{14}$ entries - petabytes |
| Solve $H^{-1} g$ | $O(n^3)$ operations |
| Mini-batch noise | Hessian estimate unstable |

---

## Conjugate Gradients (Sketch)

**Conjugate gradient** solves $H\mathbf{x} = \mathbf{b}$ without storing $H$ explicitly, using only Hessian-vector products $\mathbf{H}\mathbf{v}$. Each product costs roughly one backward pass through the network (Pearlmutter trick). Still expensive for full deep nets but used in research settings with careful approximations.

---

## Quasi-Newton: L-BFGS

**BFGS** (Broyden-Fletcher-Goldfarb-Shanno) builds an approximation to $H^{-1}$ from gradient differences across iterations:

$$
\theta_{t+1} = \theta_t - B_t \nabla L(\theta_t)
$$
> **Readable form:** Use approximate inverse Hessian $B_t$ instead of exact $H^{-1}$.

**L-BFGS** stores only the last $m$ gradient pairs - memory $O(mn)$ instead of $O(n^2)$. Works well when:

- Model has **thousands** (not millions) of parameters
- Gradients are **full-batch** (low noise)
- Loss is relatively smooth

```python
from scipy.optimize import minimize
import numpy as np

def train_small_net_lbfgs(params, loss_fn, grad_fn):
    """Full-batch L-BFGS on flattened parameter vector."""
    result = minimize(
        loss_fn, params, jac=grad_fn,
        method="L-BFGS-B", options={"maxiter": 200}
    )
    return result.x
```

Goodfellow notes L-BFGS was competitive on **small** fully connected nets before Adam became dominant.

---

## Gauss-Newton and Levenberg-Marquardt

For least-squares problems $L = \frac{1}{2}\|\mathbf{r}(\theta)\|^2$, the Hessian approximates $\mathbf{J}^\top \mathbf{J}$ (Gauss-Newton), avoiding second derivatives of $\mathbf{r}$. **Levenberg-Marquardt** adds damping:

$$
\theta_{t+1} = \theta_t - (\mathbf{J}^\top \mathbf{J} + \lambda \mathbf{I})^{-1} \mathbf{J}^\top \mathbf{r}
$$
> **Readable form:** Jacobian-based curvature plus ridge term for stability.

Used in classical computer vision and small nonlinear regression - rare in end-to-end deep learning.

---

## Why Mini-Batches Break Second-Order Methods

Stochastic gradients $\hat{\mathbf{g}}$ are noisy estimates of $\nabla L$. The Hessian estimated from noisy gradients is even noisier - Newton steps can **diverge**. Remedies:

| Approach | Idea |
|----------|------|
| Full-batch L-BFGS | Remove gradient noise |
| Damping | Add $\lambda I$ to Hessian |
| Subsampled Hessian-free | Approximate products only |
| K-FAC / Shampoo | Structured curvature approximations (modern research) |

For ImageNet-scale CNNs, **Adam** and **SGD+momentum** remain the practical defaults ([Sections 8.3-8.6](./section-03-basic-algorithms.md)).

---

## Natural Gradient (Preview)

**Natural gradient** preconditions by the Fisher information matrix - a statistical substitute for the Hessian in probabilistic models. Connects to second-order optimization in TRPO and some variational methods. Full treatment is beyond this section but shares the same scaling challenges.

---

## When Second-Order Still Appears in DL

1. **Hyperparameter optimization** inner loops on small surrogate models
2. **Meta-learning** (MAML) - higher-order derivatives through training steps
3. **Small models** on tabular or low-dimensional data as baselines
4. **Research optimizers** (K-FAC, Sophia) with structured curvature

---

## Comparison Table

| Method | Per-step cost | Memory | Mini-batch? | DL at scale? |
|--------|---------------|--------|-------------|--------------|
| SGD | $O(n)$ | $O(n)$ | Yes | Yes |
| Adam | $O(n)$ | $O(n)$ | Yes | Yes |
| Newton | $O(n^3)$ | $O(n^2)$ | No | No |
| L-BFGS | $O(mn)$ | $O(mn)$ | Rarely | Small nets only |

---

## Worked Example: 1-D Newton Step

For $L(\theta) = (\theta - 3)^2 + 1$, gradient $L' = 2(\theta - 3)$, Hessian $H = 2$.

$$
\theta_{t+1} = \theta_t - \frac{1}{2} \cdot 2(\theta_t - 3) = 3
$$
> **Readable form:** One Newton step from any starting point reaches the minimum $\theta = 3$ exactly.

Gradient descent with $\eta = 0.1$ from $\theta_0 = 0$ needs many steps; Newton needs one - but only because $H$ is constant and known.

---

## Connection to Natural Gradient and K-FAC

Modern research approximates curvature without full $H$:

- **K-FAC** (Kronecker-factored approximate curvature) assumes block structure in Fisher matrix
- **Shampoo** maintains per-layer preconditioners
- **Sophia** uses diagonal Hessian estimates

These attempt second-order benefits at first-order cost - active research area not covered in depth by Goodfellow's 2016 text but conceptually descended from this chapter.

---

## Debugging Checklist

1. If trying L-BFGS, confirm **full-batch** gradients and small parameter count.
2. Watch for **line search failures** - second-order step may overshoot; use backtracking.
3. Compare validation loss to Adam baseline - second-order is not automatically better even when it runs.
4. Profile memory - L-BFGS history still scales with parameter dimension.

---

## Natural Gradient (Preview)

The **natural gradient** preconditions updates by the Fisher information matrix $\mathbf{F}$, approximating how parameter changes affect the output distribution rather than raw Euclidean distance in weight space:

$$
\theta_{t+1} = \theta_t - \eta \, \mathbf{F}^{-1} \nabla L(\theta_t)
$$
> **Readable form:** Step in a geometry that respects the model's probabilistic output - not just weight magnitudes.

K-FAC and other approximations make natural-gradient ideas tractable for some layers. Goodfellow mentions these as research directions bridging firstand second-order thinking without storing full Hessians.

---

## When Second-Order Still Appears in Practice

| Setting | Method | Why |
|---------|--------|-----|
| Hyperparameter tuning inner loop | L-BFGS on small models | Few parameters, full-batch feasible |
| Meta-learning | Higher-order grads | Curvature of inner objective |
| Physics-informed nets | Gauss-Newton on residuals | Least-squares structure |
| Last-layer fine-tuning | Closed-form ridge | Linear head on frozen features |

For billion-parameter transformers, AdamW + warmup remains the default - not because second-order theory is wrong, but because **stochastic, high-dimensional** training favors cheap first-order steps with good heuristics.

---

## Key Takeaways

1. Second-order methods use curvature (Hessian) for faster local convergence.
2. Storing the full Hessian is impossible for modern deep networks.
3. L-BFGS approximates inverse Hessian with limited memory - works on small full-batch problems.
4. Mini-batch noise makes stochastic Newton steps unreliable.
5. First-order methods + good initialization + batch norm dominate large-scale practice.

---

## Reflection Questions

1. Why does Newton's method take one step on a 1-D quadratic $L(\theta) = a\theta^2 + b\theta + c$?
2. What is the memory cost of storing the Hessian for 1M parameters?
3. When would you try L-BFGS instead of Adam?
4. How does ill-conditioning motivate second-order methods in the first place?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, §8.6-8.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Nocedal, J., & Wright, S. (2006). *Numerical Optimization* - L-BFGS and quasi-Newton methods.
- Course 3 - [Section 8.9: Optimization Strategies](./section-08-optimization-strategies.md)

---

**Next:** [Section 8.9 - Optimization Strategies](./section-08-optimization-strategies.md)
