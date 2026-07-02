# Section 11.4: Selecting Hyperparameters

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 11.4  
> **Prerequisites:** [Section 11.3](./section-03-determining-whether-to-gather-more-data.md); [Chapter 07 — Regularization](../chapter-07-regularization/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Deep learning algorithms expose many **[hyperparameters](../../GLOSSARY.md#hyperparameter)** — settings chosen *before* training (learning rate, layer widths, [dropout](../../GLOSSARY.md#dropout) rate, weight decay). They control runtime, memory, and **effective model capacity**. Goodfellow distinguishes:

1. **Manual tuning** — requires understanding capacity, train vs. test error, and resource limits.
2. **Automatic search** — grid, random, and model-based methods; more compute, less intuition.

Goal: lowest **generalization error** subject to training and inference budget.

---

## Effective Capacity

Three factors bound what the model actually learns:

| Factor | Meaning |
|--------|---------|
| **Representational capacity** | Can the architecture express the right functions? (depth, width) |
| **Optimization** | Can SGD find a good minimum? (learning rate, initialization) |
| **Regularization** | Does the training objective penalize complex solutions? (weight decay, dropout) |

A wide network that never converges has low *effective* capacity. A tiny learning rate can stall training permanently (non-convex losses).

---

## The U-Shaped Generalization Curve

For many hyperparameters, validation error vs. capacity is **U-shaped**:

- **Left (low capacity):** [underfitting](../../GLOSSARY.md#underfitting) — high train and test error.
- **Right (high capacity):** [overfitting](../../GLOSSARY.md#overfitting) — low train error, high test error.
- **Middle:** best tradeoff.

Not every hyperparameter spans the full U:
- **Discrete** (number of units) — only finitely many points.
- **Binary** (use batch norm: yes/no) — two points.
- **One-sided** — weight decay minimum is zero; if underfitting at zero, you cannot regularize "more negatively."

Some hyperparameters only **subtract** capacity (e.g., increasing dropout).

---

## Learning Rate: Tune This First

Goodfellow: if you can tune only one hyperparameter, tune the **learning rate** $\eta$.

Training error vs. $\eta$ is U-shaped (Figure 11.1):
- **Too large:** updates overshoot; error can *increase* (in quadratic case, instability when $\eta \geq 2 \eta^*$).
- **Too small:** slow progress; may stick with high training error.

Effective capacity is highest when $\eta$ matches the optimization landscape — not when $\eta$ is largest or smallest.

---

## Manual Tuning Protocol

**If training error > target:**
- Increase capacity (layers, hidden units) if optimization is sound and regularization is not excessive.

**If test error > target:**
- Decompose: $\text{test error} = \text{train error} + \text{generalization gap}$.
- Neural nets often work best with **very low training error** and small gap via strong regularization.
- Reduce gap: more dropout, more weight decay, more data ([Section 11.3](./section-03-determining-whether-to-gather-more-data.md)).
- Best recipe: **large model + strong regularization**.

| Hyperparameter | Capacity increases when… | Caveat |
|----------------|-------------------------|--------|
| Hidden units | More units | More compute per forward pass |
| Learning rate | Set near optimum | Wrong $\eta$ lowers effective capacity |
| Conv kernel width | Wider kernels | Narrower feature maps unless padded |
| Zero padding | More padding | Preserves spatial size |
| Weight decay $\lambda$ | **Decrease** $\lambda$ | $\lambda=0$ is maximum capacity |
| Dropout rate | **Decrease** dropout | Less stochastic masking |

---

## Grid Search

For $\leq 3$ hyperparameters, **grid search** trains every combination from finite lists:

$$
\mathcal{G} = \{\eta_1,\ldots\} \times \{n_1,\ldots\} \times \{\lambda_1,\ldots\}
$$
> **Readable form:** Evaluate validation error on the Cartesian product of hyperparameter lists; pick the best.

Use **log-spaced** values: $\eta \in \{10^{-1}, 10^{-2}, \ldots\}$, units $\in \{50, 100, 200, 500, \ldots\}$.

**Repeated grids:** if best $\eta$ is at the boundary, shift and search again.

**Cost:** $O(n^m)$ trials for $m$ hyperparameters with $n$ values each — exponential blowup.

---

## Random Search

**Random search** (Bergstra & Bengio, 2012) samples joint configurations from marginal distributions:

$$
\log_{10} \eta \sim \mathcal{U}(-5, -1)
$$

$$
\eta = 10^{\log_{10} \eta}
$$
> **Readable form:** Sample learning rate log-uniformly between $10^{-5}$ and $10^{-1}$.

Similarly sample $\log(\text{hidden units})$ between $\log 50$ and $\log 2000$.

**Why it wins:** if only one hyperparameter matters, grid search wastes runs repeating the same irrelevant values; random search explores more unique values of the important dimension (Figure 11.2).

Do **not** discretize continuous hyperparameters before sampling — explore the full range at no extra trial cost.

---

## Model-Based Optimization (Preview)

Treat validation error $L(\lambda)$ as a black-box function of hyperparameters $\lambda$. **Bayesian optimization** (Spearmint, TPE, SMAC) models $L$ and balances exploration vs. exploitation.

Goodfellow's caution (2016): not yet uniformly reliable for deep learning — worth trying, not a guaranteed win. Many advanced searchers require full training runs before updating — less efficient than a human who stops bad runs early (early-stopping hyperparameter trials is an active research area).

---

## NumPy: Random Search Loop

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = make_classification(n_samples=2000, n_features=20, random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=0)

rng = np.random.default_rng(42)
best_va, best_cfg = 1.0, None

for trial in range(30):
    log_lr = rng.uniform(-5, -1)          # log10 learning rate init
    alpha = 10 ** rng.uniform(-6, -2)     # L2 penalty
    hidden = int(10 ** rng.uniform(1.3, 2.5))  # ~20 to ~316 units
    cfg = dict(hidden_layer_sizes=(hidden,), alpha=alpha,
               learning_rate_init=10 ** log_lr, max_iter=80)
    clf = MLPClassifier(**cfg, random_state=trial)
    clf.fit(X_tr, y_tr)
    va_err = 1.0 - clf.score(X_va, y_va)
    if va_err < best_va:
        best_va, best_cfg = va_err, cfg
    print(f"trial {trial:02d}  va_err={va_err:.4f}  cfg={cfg}")

print("Best:", best_va, best_cfg)
```

---

## NumPy: Learning Rate Scan (Manual)

```python
import numpy as np

def train_quadratic_1d(eta, steps=50, x0=3.0):
  """Minimize f(x)=x^2; optimal eta=1 for GD."""
  x = x0
  for _ in range(steps):
    x = x - eta * (2 * x)
  return x ** 2

etas = np.logspace(-2, 1, 30)
final_loss = [train_quadratic_1d(eta) for eta in etas]
best_idx = np.argmin(final_loss)
print(f"Best eta ~ {etas[best_idx]:.4f}, loss={final_loss[best_idx]:.6f}")
# eta > 1 diverges; illustrates U-shaped training error vs lr
```

---

## Worked Example: Street View Final Gains

The last percentage points on Street View came from **making the model larger** while respecting compute limits — train and test error stayed similar, so deficits were **underfitting**, not overfitting. Hyperparameter work increased capacity under fixed regularization constraints.

---

## Common Mistakes

1. **Tuning on the test set** — use validation; test once at the end.
2. **Grid search in 8 dimensions** — compute explosion; use random or Bayesian search.
3. **Ignoring learning rate** — tuning dropout while $\eta$ is wrong.
4. **Stopping at first good config** — boundary optimum means range was too narrow.
5. **Different training lengths per trial** — unfair comparison; fix epochs or use early stopping with patience.

---

## Connections

- **Regularization hyperparameters:** [Chapter 07](../chapter-07-regularization/README.md).
- **Debugging bad training:** [Section 11.5](./section-05-debugging-strategies.md).
- **Reproducible search logs:** [Section 11.8](./section-08-reproducibility.md).
- **Ablation after choosing HPs:** [Section 11.7](./section-07-ablation-studies.md).

---

## Key Takeaways

1. Match effective capacity to task complexity via width, depth, $\eta$, and regularization jointly.
2. Learning rate is the highest-leverage manual hyperparameter.
3. Grid search works for few dimensions; random search scales better when many HPs are inert.
4. Prefer large regularized models over small unregularized ones for test performance.
5. Automated search helps without expert starting points — but costs full training runs.

---

## Reflection Questions

1. Why does decreasing dropout *increase* effective capacity?
2. When is grid search still appropriate in 2026 practice?
3. Your best learning rate is $10^{-1}$ on a log grid — what do you do next?
4. How does early stopping interact with hyperparameters that increase capacity?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 11.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. [https://arxiv.org/abs/1206.2944](https://arxiv.org/abs/1206.2944)
- Snoek, J., et al. (2012). Practical Bayesian Optimization of Machine Learning Algorithms.

---

**Previous:** [Section 11.3 — Determining Whether to Gather More Data](./section-03-determining-whether-to-gather-more-data.md)  
**Next:** [Section 11.5 — Debugging Strategies](./section-05-debugging-strategies.md)



