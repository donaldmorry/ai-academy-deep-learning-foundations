# Section 5.6: Maximum Likelihood Estimation

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.5  
> **Prerequisites:** [Section 3.9](../chapter-03-probability-information-theory/section-09-maximum-likelihood.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Maximum likelihood estimation (MLE)** chooses parameters that maximize the probability the model assigns to observed data. Goodfellow Chapter 5.5 develops the statistical properties of MLE — consistency, asymptotic efficiency, and the conditions under which it succeeds or fails — connecting probabilistic theory to the [empirical risk](../../GLOSSARY.md#empirical-risk) minimization practiced daily in deep learning.

---

## The MLE Objective

Given i.i.d. samples $x^{(1)}, \ldots, x^{(m)}$ from $p_{\text{data}}(x; \boldsymbol{\theta})$:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \arg\max_{\boldsymbol{\theta}} \prod_{i=1}^{m} p(x^{(i)}; \boldsymbol{\theta}) = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^{m} \log p(x^{(i)}; \boldsymbol{\theta})
$$
> **Readable form:** MLE = parameters maximizing product (or sum of logs) of data probabilities.

Conditional MLE for supervised learning maximizes $p(y^{(i)} \mid \mathbf{x}^{(i)}; \boldsymbol{\theta})$.

---

## Consistency

An estimator is **consistent** if it converges to the true parameter as data grows:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} \xrightarrow{m \to \infty} \boldsymbol{\theta}_{\text{true}}
$$
> **Readable form:** With infinite data, MLE recovers the true generating parameters.

**Requirement:** the model must be **correctly specified** — $p_{\text{data}}$ is actually in the model family. Misspecification (e.g., Gaussian noise assumption when residuals are skewed) means MLE converges to best-in-class approximation, not truth.

---

## Asymptotic Normality and Efficiency

For large $m$, MLE is approximately Gaussian:

$$
\sqrt{m}(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} - \boldsymbol{\theta}_{\text{true}}) \xrightarrow{d} \mathcal{N}(0, \mathcal{I}^{-1}(\boldsymbol{\theta}_{\text{true}}))
$$
> **Readable form:** Scaled estimation error → normal distribution with variance = inverse Fisher information.

**Fisher information matrix** $\mathcal{I}$ measures how much data tells us about $\boldsymbol{\theta}$. MLE achieves the **Cramér-Rao lower bound** — lowest possible variance among unbiased estimators (asymptotically efficient).

---

## MLE and Loss Functions

| Assumption | MLE objective | Training loss |
|------------|---------------|---------------|
| Gaussian noise | $\sum (y - \hat{y})^2$ | MSE |
| Bernoulli labels | $\sum y\log\hat{y} + (1-y)\log(1-\hat{y})$ | BCE |
| Multinoulli labels | $\sum \mathbb{1}[y=k]\log\hat{y}_k$ | Cross-entropy |

Choosing a loss = choosing a generative assumption. See [Section 3.9](../chapter-03-probability-information-theory/section-09-maximum-likelihood.md).

---

## When MLE Overfits

MLE with unlimited capacity memorizes training data — likelihood on training set → maximum, but generalization fails. Finite-sample MLE has **high variance** without [regularization](./section-04-regularization.md).

**MAP** adds prior: $\arg\max \log p(\mathcal{D} \mid \boldsymbol{\theta}) + \log p(\boldsymbol{\theta})$ — trades asymptotic efficiency for better finite-sample behavior.

```python
import torch
import torch.nn as nn

# MLE: no weight decay
mle_opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# MAP ≈ MLE + L2 prior
map_opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
```

---

## MLE for Deep Networks

Neural networks define $p(y \mid \mathbf{x}; \boldsymbol{\theta})$ via softmax/sigmoid outputs. Training minimizes NLL = conditional MLE.

Challenges:
- Non-convex loss — many local optima
- Overparameterization — infinite solutions achieving zero training NLL
- SGD finds solutions that generalize despite interpolating (implicit regularization)

---

## Worked Example: Gaussian MLE Revisited

For $x^{(i)} \sim \mathcal{N}(\mu, \sigma^2)$:

$$
\hat{\mu} = \frac{1}{m}\sum x^{(i)}, \quad \hat{\sigma}^2 = \frac{1}{m}\sum(x^{(i)} - \hat{\mu})^2
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

MLE variance estimator is biased (uses $1/m$ not $1/(m-1)$). Unbiased estimator sacrifices likelihood maximization for $\mathbb{E}[\hat{\sigma}^2] = \sigma^2$.

---

## Common Mistakes

1. **Assuming MLE always finds global optimum** — non-convex losses have local optima.
2. **Ignoring model misspecification** — MLE is optimal only if model is correct.
3. **Confusing training likelihood with generalization** — high train likelihood can mean overfitting.
4. **Using MSE without checking Gaussian assumption** — misspecified model.
5. **Expecting finite-sample efficiency without regularization** — high-capacity models need priors.

---

## Key Takeaways

1. MLE maximizes data likelihood; log-likelihood for computation.
2. Consistent and asymptotically efficient under correct specification.
3. Standard losses (MSE, cross-entropy) are MLE under distributional assumptions.
4. Finite-sample MLE overfits without regularization — use MAP or explicit penalties.
5. Deep learning does conditional MLE via NLL minimization.

---

## Worked Example: Bernoulli MLE for Click-Through Rate

Observe $n = 1000$ ad impressions with $k = 23$ clicks. Bernoulli MLE for click probability:

$$
\hat{\phi}_{\mathrm{MLE}} = \frac{k}{n} = 0.023
$$
> **Readable form:** MLE click rate = clicks divided by impressions.

```python
import numpy as np
from scipy import stats

k, n = 23, 1000
phi_mle = k / n

# 95% Wilson score interval (better than normal approx for rare events)
from statsmodels.stats.proportion import proportion_confint
lo, hi = proportion_confint(k, n, method='wilson')
print(f"MLE φ = {phi_mle:.4f}, 95% CI: [{lo:.4f}, {hi:.4f}]")

# scipy Bernoulli MLE via fit (treats each trial)
data = np.array([1]*k + [0]*(n-k))
print(f"scipy fit: {data.mean():.4f}")
```

---

## Fisher Information and the Cramér-Rao Bound

The **Fisher information** $\mathcal{I}(\theta)$ quantifies how much a single sample tells us about $\theta$. For Bernoulli:

$$
\mathcal{I}(\phi) = \frac{1}{\phi(1-\phi)}
$$
> **Readable form:** Information is highest when $\phi = 0.5$ (most uncertain); lowest at extremes.

The Cramér-Rao bound states no unbiased estimator can have variance below $1/(m\mathcal{I}(\theta))$. MLE achieves this bound asymptotically — it is **efficient** in the large-data limit.

---

## MLE Under Model Misspecification

If true noise is Laplace but we use Gaussian MLE (MSE), the estimator converges to the conditional **median** (for Laplace) disguised as a mean minimizer — not the true mean. Always inspect residual distributions after training:

```python
import matplotlib.pyplot as plt

# After regression training
residuals = y_test.numpy() - model(X_test).detach().numpy().squeeze()
plt.hist(residuals, bins=50)
plt.title("Residual distribution — should look Gaussian for MSE")
```

Skewed or heavy-tailed residuals suggest a different likelihood.

---

## Poisson Regression: Count Data MLE

For non-negative integer counts $y \in \{0, 1, 2, \ldots\}$, model $y \sim \text{Poisson}(\lambda)$ with $\lambda = \exp(\mathbf{w}^\top \mathbf{x})$:

$$
\log p(y \mid \mathbf{x}) = y \log\lambda - \lambda - \log(y!)
$$
> **Readable form:** Log-likelihood = count times log rate minus rate minus factorial correction.

Minimizing negative log-likelihood yields **Poisson regression** — the natural extension of linear regression to count data:

```python
import torch
import torch.nn as nn

class PoissonRegressor(nn.Chapter):
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x):
        return torch.exp(self.linear(x))  # rate λ > 0

model = PoissonRegressor(5)
x = torch.randn(32, 5)
y = torch.poisson(torch.ones(32, 1) * 2)  # counts

lam = model(x)
nll = (lam - y * torch.log(lam + 1e-8)).mean()  # drop constant log(y!)
nll.backward()
```

Choosing the right likelihood prevents applying Gaussian MSE to count or binary data.

---

## Reflection Questions

1. Why is the MLE variance estimator biased, and when does the bias matter?
2. How does MAP relate to MLE when the prior is uniform?
3. What happens to MLE consistency under model misspecification?
4. Why do deep networks achieve zero training NLL yet still generalize?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 3.9 — Maximum Likelihood](../chapter-03-probability-information-theory/section-09-maximum-likelihood.md)
- Cramér, H. (1946). *Mathematical Methods of Statistics*. Princeton.

---

**Next:** [Section 5.7 — Bayesian Statistics](./section-07-bayesian-statistics.md)



