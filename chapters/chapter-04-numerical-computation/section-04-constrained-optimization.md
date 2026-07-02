# Section 4.4: Constrained Optimization

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4.4  
> **Prerequisites:** [Section 4.3](./section-03-gradient-based-optimization.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Unconstrained optimization** lets parameters roam freely over $\mathbb{R}^n$. **Constrained optimization** requires solutions to satisfy additional conditions — equality constraints $g(\mathbf{x}) = 0$ or inequality constraints $h(\mathbf{x}) \leq 0$. Goodfellow's Chapter 4.4 introduces **Lagrange multipliers** and the **Karush-Kuhn-Tucker (KKT)** conditions that characterize optimal solutions.

While most neural network training is unconstrained, constraints appear in weight normalization, adversarial robustness, fairness criteria, and support vector machines.

---

## Equality Constraints and Lagrange Multipliers

Minimize $f(\mathbf{x})$ subject to $g(\mathbf{x}) = 0$. At the optimum, $\nabla f$ and $\nabla g$ are parallel (cannot move along $g=0$ without changing $f$ unless gradients align):

$$
\nabla f(\mathbf{x}^*) + \lambda \nabla g(\mathbf{x}^*) = 0, \quad g(\mathbf{x}^*) = 0
$$
> **Readable form:** Gradient of objective + λ × gradient of constraint = 0, and constraint is satisfied.

$\lambda$ is the **Lagrange multiplier** — measures sensitivity of optimal value to tightening the constraint.

**Lagrangian:**

$$
\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda g(\mathbf{x})
$$
> **Readable form:** Lagrangian = objective plus multiplier times constraint.

Stationary points of $\mathcal{L}$ w.r.t. $(\mathbf{x}, \lambda)$ solve the constrained problem (for convex cases).

```python
import numpy as np
from scipy.optimize import minimize

# Minimize x^2 + y^2 subject to x + y = 1
# Analytical: x* = y* = 0.5, f* = 0.5

def objective(v):
    return v[0]**2 + v[1]**2

constraint = {'type': 'eq', 'fun': lambda v: v[0] + v[1] - 1}

result = minimize(objective, [0.0, 0.0], constraints=constraint)
print(f"x* = {result.x}, f* = {result.fun:.4f}")  # [0.5, 0.5], 0.5
```

---

## Inequality Constraints and KKT Conditions

For $h(\mathbf{x}) \leq 0$, the constraint may be **inactive** ($h < 0$, ignore it) or **active** ($h = 0$, binds like equality). KKT conditions generalize Lagrange multipliers:

$$
\nabla f + \sum_i \lambda_i \nabla h_i = 0, \quad h_i \leq 0, \quad \lambda_i \geq 0, \quad \lambda_i h_i = 0
$$
> **Readable form:** Same as equality case, plus: constraints satisfied, multipliers non-negative, and either constraint binds or multiplier is zero.

The **complementary slackness** condition $\lambda_i h_i = 0$ says: if constraint is slack ($h_i < 0$), its multiplier is zero.

---

## Geometric Intuition

At a constrained minimum, the feasible set's boundary is tangent to a level set of $f$. For inequalities, the optimum lies either where $\nabla f = 0$ inside the feasible region (unconstrained interior optimum) or on the boundary where a constraint is active.

**Analogy:** Finding the lowest point in a valley while staying inside a fenced area — you either stand in the valley bottom (if inside fence) or press against the fence where it blocks further descent.

---

## Support Vector Machines (SVM)

The SVM primal minimizes $\|\mathbf{w}\|^2$ subject to margin constraints $y_i(\mathbf{w}^\top \mathbf{x}_i + b) \geq 1$. The Lagrangian dual yields a quadratic program solved via KKT — only **support vectors** (active constraints) matter.

Connection to Course 1 [SVM chapters](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-05-support-vector-machines/README.md) and hinge loss as a relaxed constraint.

---

## Projected Gradient Descent

When constraints define a convex set $\mathcal{C}$, **projected gradient descent** alternates:

$$
\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}\left(\mathbf{x}_t - \eta \nabla f(\mathbf{x}_t)\right)
$$
> **Readable form:** Take a gradient step, then project back onto the feasible set.

Example: constrain $\|\mathbf{w}\|_2 = 1$ by projecting $\mathbf{w} \leftarrow \mathbf{w} / \|\mathbf{w}\|$ after each step.

```python
import torch

w = torch.randn(5, requires_grad=True)
target_norm = 1.0

for step in range(100):
    loss = (w**2).sum()  # example objective
    loss.backward()
    with torch.no_grad():
        w -= 0.1 * w.grad
        w /= w.norm()  # project to unit sphere
        w.grad.zero_()

print(f"||w|| after projection: {w.norm():.4f}")  # 1.0
```

---

## Adversarial Robustness Constraints

Finding adversarial perturbation $\boldsymbol{\delta}$:

$$
\max_{\|\boldsymbol{\delta}\|_\infty \leq \epsilon} L(f(\mathbf{x} + \boldsymbol{\delta}), y)
$$
> **Readable form:** Maximize loss over perturbations bounded by $\epsilon$ in infinity-norm.

This is constrained optimization over $\boldsymbol{\delta}$. PGD (projected gradient descent) is the standard attack — gradient ascent on $\boldsymbol{\delta}$ with projection onto the $\epsilon$-ball.

---

## Penalty and Barrier Methods

Instead of hard constraints, add **penalty terms**:

$$
\min_{\mathbf{x}} f(\mathbf{x}) + \mu \sum_i \max(0, h_i(\mathbf{x}))^2
$$
> **Readable form:** Penalize violations of inequality constraints with growing quadratic cost.

**Barrier methods** add $-\frac{1}{\mu}\sum \log(-h_i(\mathbf{x}))$ to keep iterates strictly inside feasible region — interior point methods.

Neural network **weight decay** is not a hard constraint but a soft penalty approximating a Gaussian prior ([Section 5.7](../chapter-05-machine-learning-basics/section-07-bayesian-statistics.md)).

---

## Constrained Optimization in Deep Learning

| Application | Constraint type | Method |
|-------------|----------------|--------|
| Weight normalization | $\|\mathbf{w}\| = 1$ | Projection / reparameterization |
| Adversarial training | $\|\boldsymbol{\delta}\|_\infty \leq \epsilon$ | PGD |
| Fairness | Demographic parity bounds | Lagrangian dual |
| Quantization | Weights in discrete set | Projection / STE |
| Lipschitz networks | Spectral norm $\leq 1$ | Power iteration per layer |

---

## SVM Dual: Lagrangian in Practice

The SVM dual maximizes over multipliers $\alpha_i$ subject to box constraints:

$$
\max_{\boldsymbol{\alpha}} \sum_i \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j \mathbf{x}_i^\top \mathbf{x}_j
$$
> **Readable form:** Dual objective = sum of multipliers minus half the weighted kernel similarity among support vectors.

Subject to $0 \leq \alpha_i \leq C$ and $\sum_i \alpha_i y_i = 0$. Only examples with $\alpha_i > 0$ are **support vectors** — the active constraints.

```python
from sklearn.svm import SVC
import numpy as np

X = np.random.randn(50, 2)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

svm = SVC(kernel='linear', C=1.0)
svm.fit(X, y)
print(f"Support vectors: {svm.n_support_.sum()} / {len(X)}")
print(f"Dual coef shape: {svm.dual_coef_.shape}")
```

The dual formulation converts constrained primal optimization into a finite-dimensional problem over $m$ multipliers.

---

## Spectral Norm Constraints in Deep Networks

Constraining layer weight spectral norm $\|\mathbf{W}\|_2 \leq 1$ enforces Lipschitz continuity — useful for GAN stability and certified robustness:

$$
\|\mathbf{W}\|_2 = \sigma_{\max}(\mathbf{W}) = \max_{\|\mathbf{v}\|=1} \|\mathbf{W}\mathbf{v}\|
$$
> **Readable form:** Spectral norm = largest singular value = maximum output amplification.

Power iteration approximates $\sigma_{\max}$ without full SVD — applied after each gradient step in **spectral normalization**.

---

## Common Mistakes

1. **Ignoring inactive constraints** — only active constraints affect the optimum.
2. **Wrong sign on Lagrange multiplier** — depends on minimize vs maximize convention.
3. **Forgetting complementary slackness** — $\lambda_i > 0$ implies $h_i = 0$.
4. **Using penalty methods with too small $\mu$** — constraints violated at solution.
5. **Confusing hard projection with soft weight decay** — different mechanisms.

---

## Key Takeaways

1. Lagrange multipliers handle equality constraints via the Lagrangian.
2. KKT conditions extend to inequalities with complementary slackness.
3. Projected gradient descent enforces constraints by projection after each step.
4. SVMs and adversarial training are practical constrained optimization problems.
5. Penalty/barrier methods soften constraints into the objective.

---

## Reflection Questions

1. Why must $\nabla f$ and $\nabla g$ be parallel at a constrained optimum (equality case)?
2. What does complementary slackness $\lambda_i h_i = 0$ mean geometrically?
3. How is PGD for adversarial examples a projected gradient method?
4. When would weight normalization be preferred over L2 weight decay?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge.
- Course 1 — [Chapter 05: Support Vector Machines](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-05-support-vector-machines/README.md)

---

**Next:** [Section 4.5 — Numerically Stable Softmax](./section-05-numerically-stable-softmax.md)
