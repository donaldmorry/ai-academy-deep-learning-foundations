# Section 3.5: Expectation and Variance

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3.8  
> **Prerequisites:** [Section 3.2](./section-02-random-variables.md); [Section 3.3](./section-03-common-distributions.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Expectation** is the probability-weighted average of a random variable — the "center of mass" of a distribution. **Variance** measures how spread out values are around that center. Together they summarize distributions compactly and appear in every loss function, optimizer analysis, and generalization bound in deep learning.

Goodfellow emphasizes three operations you must master: computing expectations, applying **linearity**, and tracking how variance propagates through sums (especially when variables are dependent or independent).

---

## Expectation (Expected Value)

For a function $f(x)$ of random variable $x$:

$$
\mathbb{E}_{x \sim P}[f(x)] = \sum_x f(x)\, P(x) \quad \text{(discrete)} \qquad \mathbb{E}_{x \sim p}[f(x)] = \int f(x)\, p(x)\, dx \quad \text{(continuous)}
$$
> **Readable form:** Expected value = sum (or integral) of outcome × probability of that outcome.

**Analogy:** Expectation is the balance point of a seesaw with weights $P(x)$ placed at positions $f(x)$.

For the identity function, $\mathbb{E}[x]$ is the **mean** — the first moment of the distribution.

```python
import numpy as np

# Discrete: fair die, E[X] = (1+2+3+4+5+6)/6
faces = np.arange(1, 7)
pmf = np.ones(6) / 6
expected = np.sum(faces * pmf)
print(f"E[X] for fair die = {expected:.1f}")  # 3.5

# Continuous: standard Gaussian, E[X] = 0
samples = np.random.randn(100_000)
print(f"Empirical E[X] ≈ {samples.mean():.4f}")
```

---

## Linearity of Expectation

Expectation is always linear — even when variables are **dependent**:

$$
\mathbb{E}[a f(x) + b g(y)] = a\, \mathbb{E}[f(x)] + b\, \mathbb{E}[g(y)]
$$
> **Readable form:** Expectation of a weighted sum = weighted sum of expectations.

This is enormously powerful. For example, the expected value of a sum equals the sum of expected values:

$$
\mathbb{E}\left[\sum_i x_i\right] = \sum_i \mathbb{E}[x_i]
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

No independence required. This property underpins [bias-variance decomposition](../../GLOSSARY.md#bias-variance) proofs and the analysis of mini-batch gradient estimates.

---

## Variance and Standard Deviation

**Variance** measures squared deviation from the mean:

$$
\mathrm{Var}(f(x)) = \mathbb{E}\left[(f(x) - \mathbb{E}[f(x)])^2\right]
$$
> **Readable form:** Variance = average squared distance from the expected value.

Equivalently (often easier for computation):

$$
\mathrm{Var}(f(x)) = \mathbb{E}[f(x)^2] - (\mathbb{E}[f(x)])^2
$$
> **Readable form:** Variance = mean of squares minus square of mean.

**Standard deviation** $\sigma = \sqrt{\mathrm{Var}(x)}$ restores the original units — if $x$ is in meters, $\sigma$ is in meters.

```python
import numpy as np

x = np.random.randn(50_000)
var_computed = np.mean((x - x.mean())**2)
var_formula = np.mean(x**2) - x.mean()**2
print(f"Direct: {var_computed:.4f}, Formula: {var_formula:.4f}")
# Both ≈ 1.0 for standard Gaussian
```

---

## Variance of Sums

Unlike expectation, variance of a sum **does** depend on dependence structure:

$$
\mathrm{Var}(x + y) = \mathrm{Var}(x) + \mathrm{Var}(y) + 2\,\mathrm{Cov}(x, y)
$$
> **Readable form:** Variance of sum = sum of variances plus twice the covariance.

If $x$ and $y$ are **independent**, $\mathrm{Cov}(x,y) = 0$:

$$
\mathrm{Var}(x + y) = \mathrm{Var}(x) + \mathrm{Var}(y)
$$
> **Readable form:** For independent variables, the variance of their sum is the sum of their variances.

For $n$ **i.i.d.** (independent and identically distributed) variables with variance $\sigma^2$:

$$
\mathrm{Var}\left(\frac{1}{n}\sum_{i=1}^{n} x_i\right) = \frac{\sigma^2}{n}
$$
> **Readable form:** Averaging $n$ independent samples reduces variance by factor $1/n$.

This is why larger mini-batches produce lower-variance gradient estimates in [SGD](../../GLOSSARY.md#stochastic-gradient-descent) — and why the standard error of the mean shrinks as $\sigma/\sqrt{n}$.

---

## Covariance and Correlation

**Covariance** measures how two variables move together:

$$
\mathrm{Cov}(x, y) = \mathbb{E}[(x - \mathbb{E}[x])(y - \mathbb{E}[y])]
$$
> **Readable form:** Covariance = average product of centered deviations; positive if variables tend to rise/fall together.

**Correlation** normalizes to $[-1, 1]$:

$$
\mathrm{Corr}(x, y) = \frac{\mathrm{Cov}(x, y)}{\sigma_x \sigma_y}
$$
> **Readable form:** Correlation = covariance scaled by both standard deviations.

For vector $\mathbf{x} \in \mathbb{R}^n$, the **covariance matrix** $\boldsymbol{\Sigma}$ has entries $\Sigma_{ij} = \mathrm{Cov}(x_i, x_j)$. Diagonal entries are variances; off-diagonals are covariances. The multivariate Gaussian ([Section 3.3](./section-03-common-distributions.md)) is entirely specified by mean $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$.

```python
import numpy as np

# Two correlated features
mean = [0, 0]
cov = [[1.0, 0.8],
       [0.8, 1.0]]
samples = np.random.multivariate_normal(mean, cov, size=5000)

empirical_cov = np.cov(samples, rowvar=False)
print("Empirical covariance matrix:\n", np.round(empirical_cov, 2))
```

---

## Expectations of Common Distributions

| Distribution | $\mathbb{E}[x]$ | $\mathrm{Var}(x)$ |
|--------------|---------------|-------------------|
| Bernoulli($\phi$) | $\phi$ | $\phi(1-\phi)$ |
| Uniform$[a,b]$ | $(a+b)/2$ | $(b-a)^2/12$ |
| Gaussian($\mu, \sigma^2$) | $\mu$ | $\sigma^2$ |
| Exponential($\lambda$) | $1/\lambda$ | $1/\lambda^2$ |

Memorizing these avoids re-deriving from integrals during modeling.

---

## Expectation in Loss Functions

The **risk** of a predictor $f$ is expected loss over the data distribution:

$$
R(f) = \mathbb{E}_{(\mathbf{x}, y) \sim p_{\text{data}}}[L(f(\mathbf{x}), y)]
$$
> **Readable form:** True risk = average loss over all possible data drawn from the true distribution.

We minimize **empirical risk** — expectation under the empirical distribution ([Section 3.3](./section-03-common-distributions.md)):

$$
\hat{R}(f) = \frac{1}{m}\sum_{i=1}^{m} L(f(\mathbf{x}^{(i)}), y^{(i)})
$$
> **Readable form:** Empirical risk = average loss on training set.

The gap between $\hat{R}$ and $R$ is where [overfitting](../../GLOSSARY.md#overfitting) lives ([Chapter 05](../chapter-05-machine-learning-basics/README.md)).

---

## Worked Example: Mini-Batch Gradient Variance

Let $g_i = \nabla_\theta L(f(\mathbf{x}^{(i)}), y^{(i)})$ be the per-example gradient. Full-batch gradient:

$$
\mathbf{g} = \frac{1}{m}\sum_{i=1}^{m} g_i, \quad \mathbb{E}[\mathbf{g}] = \nabla_\theta \hat{R}
$$
> **Readable form:** This derivative measures local sensitivity: a larger magnitude means the output changes more for a small input change.

For a mini-batch $\mathcal{B}$ of size $b$:

$$
\hat{\mathbf{g}} = \frac{1}{b}\sum_{i \in \mathcal{B}} g_i
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

If examples are i.i.d. with per-example gradient variance $\boldsymbol{\Sigma}_g$:

$$
\mathrm{Cov}(\hat{\mathbf{g}}) = \frac{1}{b}\, \boldsymbol{\Sigma}_g
$$
> **Readable form:** Mini-batch gradient covariance shrinks as $1/b$ — larger batches, stabler updates.

```python
import torch

# Demonstrate variance reduction with batch size
m, d = 1000, 10
gradients = torch.randn(m, d)  # pretend per-example gradients

for batch_size in [1, 8, 64, 256]:
    batch_grads = gradients[torch.randint(0, m, (10_000, batch_size))]
    mean_grads = batch_grads.mean(dim=1)
    var = mean_grads.var(dim=0).mean().item()
    print(f"Batch size {batch_size:3d}: mean gradient variance ≈ {var:.4f}")
```

---

## Covariance in Batch Normalization

[Batch normalization](../chapter-08-optimization/README.md) standardizes activations using batch mean and variance:

$$
\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}
$$
> **Readable form:** Normalized activation = (value − batch mean) / batch standard deviation.

During training, $\mu_{\mathcal{B}}$ and $\sigma_{\mathcal{B}}^2$ are random (depend on which examples land in the batch). At test time, running averages replace batch statistics — a train/test mismatch that must be handled carefully.

---

## Common Mistakes

1. **Assuming $\mathrm{Var}(x+y) = \mathrm{Var}(x) + \mathrm{Var}(y)$ without independence** — covariance term matters.
2. **Confusing variance and standard deviation** — reporting $\sigma^2$ when users expect $\sigma$.
3. **Using sample variance with wrong denominator** — $n$ vs $n-1$ (Bessel's correction) for unbiased estimate.
4. **Ignoring correlation in feature preprocessing** — whitening uses $\boldsymbol{\Sigma}^{-1/2}$ precisely because features correlate.
5. **Expecting zero variance with stochastic training** — mini-batch noise is a feature, not always a bug.

---

## Connection to Information Theory

Expectation is the operator in [entropy](../../GLOSSARY.md#entropy) definition:

$$
H(X) = -\mathbb{E}_{x \sim P}[\log P(x)]
$$
> **Readable form:** Entropy = negative expected log-probability.

Cross-entropy and KL divergence are also expectations ([Section 3.7](./section-07-kl-divergence-and-cross-entropy.md)).

---

## Key Takeaways

1. Expectation is the probability-weighted average; variance measures spread around it.
2. Expectation is linear always; variance of sums requires accounting for covariance.
3. Averaging $n$ i.i.d. samples reduces variance by $1/n$ — foundation of SGD analysis.
4. Covariance matrices describe multivariate relationships; essential for Gaussians and PCA.
5. Empirical risk is an expectation under the empirical distribution — the quantity we actually minimize.

---

## Reflection Questions

1. Why does $\mathbb{E}[x+y] = \mathbb{E}[x] + \mathbb{E}[y]$ hold even when $x$ and $y$ are dependent?
2. How does mini-batch size affect gradient estimate variance?
3. What does a correlation of −0.9 between two features imply for modeling?
4. Why is the covariance matrix always symmetric and positive semi-definite?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 3.8. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Bias-Variance Tradeoff](../../GLOSSARY.md#bias-variance)
- [GLOSSARY: Stochastic Gradient Descent](../../GLOSSARY.md#stochastic-gradient-descent)

---

**Next:** [Section 3.6 — Information Theory](./section-06-information-theory.md)


