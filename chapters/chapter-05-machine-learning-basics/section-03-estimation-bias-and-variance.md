# Section 5.3: Estimation, Bias, and Variance

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.4  
> **Prerequisites:** [Section 5.2](./section-02-capacity-and-overfitting.md); [Section 3.5](../chapter-03-probability-information-theory/section-05-expectation-and-variance.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

The **[bias-variance tradeoff](../../GLOSSARY.md#bias-variance)** decomposes generalization error into three parts: **bias** (systematic error from wrong assumptions), **variance** (sensitivity to which training set you drew), and **irreducible error** (noise in the data itself). Goodfellow's Chapter 5.4 formalizes why increasing [capacity](../../GLOSSARY.md#capacity) reduces bias but increases variance — the fundamental tension in model selection.

---

## The Decomposition (Squared Loss)

For regression with squared loss, training set $\mathcal{D}$ producing estimator $\hat{f}$:

$$
\mathbb{E}_{\mathcal{D}, \epsilon}\left[(y - \hat{f}(\mathbf{x}))^2\right] = \underbrace{\mathrm{Bias}(\hat{f}(\mathbf{x}))^2}_{\text{systematic}} + \underbrace{\mathrm{Var}(\hat{f}(\mathbf{x}))}_{\text{sensitivity}} + \underbrace{\sigma^2}_{\text{noise}}
$$
> **Readable form:** Expected squared error = squared bias + variance + irreducible noise variance.

Where:
- $\mathrm{Bias}(\hat{f}(\mathbf{x})) = \mathbb{E}_{\mathcal{D}}[\hat{f}(\mathbf{x})] - f^*(\mathbf{x})$ — average prediction minus true function
- $\mathrm{Var}(\hat{f}(\mathbf{x})) = \mathbb{E}_{\mathcal{D}}[(\hat{f}(\mathbf{x}) - \mathbb{E}_{\mathcal{D}}[\hat{f}(\mathbf{x})])^2]$ — spread across training sets

---

## Bias: Systematic Error

**High bias** means the model consistently misses the target — wrong functional form, insufficient capacity.

> **Analogy:** A broken scale that always reads 2 kg too heavy — predictable error.

Examples:
- Linear model on parabolic data
- Shallow network on complex vision task
- Underfitting regime ([Section 5.2](./section-02-capacity-and-overfitting.md))

**Remedy:** increase capacity, add features, reduce regularization.

---

## Variance: Sensitivity to Training Data

**High variance** means the model changes dramatically when retrained on different samples — memorizing noise.

> **Analogy:** A scale that gives wildly different readings each time you step on it — unpredictable.

Examples:
- High-degree polynomial on few points
- Deep network on small dataset without regularization
- Overfitting regime

**Remedy:** more data, regularization, simpler model, ensemble averaging.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

np.random.seed(0)
n_trials, n_points = 50, 15

def fit_and_predict(degree, X_train, y_train, X_test):
    poly = PolynomialFeatures(degree)
    return LinearRegression().fit(poly.fit_transform(X_train), y_train).predict(poly.transform(X_test))

X_test = np.linspace(-1, 1, 100).reshape(-1, 1)
preds_low, preds_high = [], []

for _ in range(n_trials):
    X = np.random.uniform(-1, 1, n_points).reshape(-1, 1)
    y = np.sin(2 * np.pi * X).ravel() + np.random.randn(n_points) * 0.3
    preds_low.append(fit_and_predict(1, X, y, X_test))
    preds_high.append(fit_and_predict(14, X, y, X_test))

# Low degree: similar predictions across trials (low variance)
# High degree: wildly different (high variance)
print(f"Degree 1 prediction std at x=0: {np.std([p[50] for p in preds_low]):.4f}")
print(f"Degree 14 prediction std at x=0: {np.std([p[50] for p in preds_high]):.4f}")
```

---

## The Tradeoff

| Model complexity | Bias | Variance | Total error |
|-----------------|------|----------|-------------|
| Too simple | High | Low | High (bias dominates) |
| Just right | Low | Low | Low |
| Too complex | Low | High | High (variance dominates) |

Increasing complexity: bias ↓, variance ↑. Optimal complexity minimizes the sum.

---

## Bias-Variance in Deep Learning

Classical U-curve still applies in many settings, but large overparameterized networks trained with SGD exhibit **benign overfitting** and **double descent** — variance does not always monotonically increase with capacity.

Practical implications:
- SGD noise acts as implicit regularization (reduces effective variance)
- Early stopping trades bias for variance
- Ensembles reduce variance without increasing bias

---

## Estimators and Statistical Properties

An **estimator** $\hat{\theta}$ is a function of data estimating true parameter $\theta^*$:

| Property | Meaning |
|----------|---------|
| **Unbiased** | $\mathbb{E}[\hat{\theta}] = \theta^*$ |
| **Consistent** | $\hat{\theta} \to \theta^*$ as $m \to \infty$ |
| **Efficient** | Lowest variance among unbiased estimators |

MLE is consistent and asymptotically efficient ([Section 5.6](./section-06-maximum-likelihood-estimation.md)). Sample variance with $1/m$ denominator is biased; $1/(m-1)$ is unbiased.

---

## Connection to Regularization

L2 regularization increases bias slightly but can dramatically reduce variance — net improvement in generalization error. [Ridge regression](../chapter-04-numerical-computation/section-08-linear-least-squares.md) is the textbook example.

---

## Worked Example: Explicit Bias-Variance Decomposition

For a noisy target $y = f^*(\mathbf{x}) + \epsilon$ with $\epsilon \sim \mathcal{N}(0, \sigma^2)$, simulate the decomposition at a fixed test point:

$$
\mathbb{E}[(y - \hat{f})^2] = \underbrace{(\mathbb{E}[\hat{f}] - f^*)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}[(\hat{f} - \mathbb{E}[\hat{f}])^2]}_{\text{variance}} + \sigma^2
$$
> **Readable form:** Total error = squared average prediction error + prediction spread across datasets + irreducible noise.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

np.random.seed(42)
f_star = lambda x: np.sin(2 * np.pi * x)
x_test = 0.3
n_trials = 200

def trial_error(degree):
    preds = []
    for _ in range(n_trials):
        X = np.random.uniform(0, 1, 20).reshape(-1, 1)
        y = f_star(X).ravel() + np.random.randn(20) * 0.3
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        model.fit(X, y)
        preds.append(model.predict([[x_test]])[0])
    preds = np.array(preds)
    bias_sq = (preds.mean() - f_star(x_test))**2
    variance = preds.var()
    return bias_sq, variance

for d in [1, 5, 15]:
    b2, v = trial_error(d)
    print(f"Degree {d:2d}: bias²={b2:.4f}, variance={v:.4f}, total={b2+v:.4f}")
```

Degree 1: high bias², low variance. Degree 15: low bias², high variance.

---

## Ensembles Reduce Variance

Averaging $M$ independent models with variance $\sigma^2$ each:

$$
\mathrm{Var}\left(\frac{1}{M}\sum_{j=1}^{M} \hat{f}_j\right) = \frac{\sigma^2}{M}
$$
> **Readable form:** Ensemble variance = single-model variance divided by number of models.

```python
import torch
import torch.nn as nn

models = [nn.Linear(10, 1) for _ in range(5)]
X = torch.randn(32, 10)

# Single model prediction
single_pred = models[0](X)

# Ensemble: average predictions
ensemble_pred = torch.stack([m(X) for m in models]).mean(dim=0)
```

[Bagging](../../GLOSSARY.md#bagging) and deep ensembles exploit this — each model trained on different data or initialization contributes uncorrelated errors that cancel in the average.

---

## Bootstrap Estimation of Variance

When you cannot retrain on multiple datasets, **bootstrap resampling** estimates prediction variance:

1. Draw $B$ bootstrap samples (sample with replacement from training set)
2. Train model on each sample
3. Compute variance of predictions at each test point

This quantifies epistemic uncertainty without a full Bayesian treatment ([Section 5.7](./section-07-bayesian-statistics.md)).

---

## Common Mistakes

1. **Assuming zero training error means low variance** — may be extreme overfitting.
2. **Confusing bias in statistics with bias term in neural networks** — unrelated concepts.
3. **Ignoring irreducible error** — no model beats Bayes error on noisy labels.
4. **Applying classical tradeoff dogmatically to all deep learning** — double descent exists.
5. **Using test set to estimate variance** — need multiple train sets or bootstrap.

---

## Key Takeaways

1. Generalization error decomposes into bias² + variance + irreducible noise.
2. High bias = systematic underfitting; high variance = sensitivity to training set.
3. Increasing model complexity reduces bias, increases variance.
4. More data reduces variance without increasing bias.
5. Regularization navigates the tradeoff deliberately.

---

## Reflection Questions

1. Which dominates in a degree-20 polynomial on 15 points: bias or variance?
2. How does collecting more training data affect bias and variance?
3. Why do model ensembles reduce variance?
4. What is irreducible error and can any model eliminate it?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Bias-Variance Tradeoff](../../GLOSSARY.md#bias-variance)
- [Lab 05](./section-lab-05-machine-learning-basics.md)

---

**Next:** [Section 5.4 — Regularization](./section-04-regularization.md)



