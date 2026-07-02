# Section 3.9: Maximum Likelihood

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3 (MLE framework); Chapter 5.5  
> **Prerequisites:** [Section 3.7](./section-07-kl-divergence-and-cross-entropy.md); [Section 3.3](./section-03-common-distributions.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Maximum likelihood estimation (MLE)** chooses model parameters $\boldsymbol{\theta}$ that make the observed training data as probable as possible under the model. Formally:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \arg\max_{\boldsymbol{\theta}} \prod_{i=1}^{m} p(x^{(i)}; \boldsymbol{\theta}) = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^{m} \log p(x^{(i)}; \boldsymbol{\theta})
$$
> **Readable form:** MLE = parameters that maximize the product (or sum of logs) of data probabilities.

This single principle unifies MSE for regression, cross-entropy for classification, and Gaussian fitting — every loss function in deep learning has a probabilistic reading as negative log-likelihood.

---

## Why Log-Likelihood?

Products of many probabilities underflow floating-point arithmetic ([Section 4.1](../chapter-04-numerical-computation/section-01-overflow-and-underflow.md)). Taking logs converts products to sums:

$$
\log \prod_{i=1}^{m} p(x^{(i)}; \boldsymbol{\theta}) = \sum_{i=1}^{m} \log p(x^{(i)}; \boldsymbol{\theta})
$$
> **Readable form:** Log-likelihood = sum of per-example log-probabilities.

Since $\log$ is monotonically increasing, maximizing likelihood equals maximizing log-likelihood. We **minimize negative log-likelihood (NLL)** in optimizers:

$$
\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{m}\sum_{i=1}^{m} \log p(x^{(i)}; \boldsymbol{\theta})
$$
> **Readable form:** Training loss = average negative log-probability of data under the model.

---

## MLE and Empirical Risk Minimization

The **empirical distribution** $\hat{p}$ places mass $1/m$ on each training point ([Section 3.3](./section-03-common-distributions.md)). MLE minimizes:

$$
D_{\mathrm{KL}}(\hat{p} \| p_{\boldsymbol{\theta}}) = \mathbb{E}_{\hat{p}}[\log \hat{p}(x)] - \mathbb{E}_{\hat{p}}[\log p_{\boldsymbol{\theta}}(x)]
$$
> **Readable form:** KL from empirical data to model = constant minus log-likelihood.

The first term is constant w.r.t. $\boldsymbol{\theta}$, so minimizing KL = maximizing likelihood = minimizing NLL. **Training is empirical risk minimization** with loss $-\log p_{\boldsymbol{\theta}}(x)$ ([Section 5.1](../chapter-05-machine-learning-basics/section-01-learning-algorithms.md)).

---

## Worked Example: Fitting a Gaussian via MLE

Given i.i.d. samples $x^{(1)}, \ldots, x^{(m)} \sim \mathcal{N}(\mu, \sigma^2)$, maximize:

$$
\sum_{i=1}^{m} \log \mathcal{N}(x^{(i)}; \mu, \sigma^2) = -\frac{m}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{m}(x^{(i)} - \mu)^2
$$
> **Readable form:** Log-likelihood = constants minus scaled sum of squared errors.

Setting derivatives to zero:

$$
\hat{\mu}_{\mathrm{MLE}} = \frac{1}{m}\sum_{i=1}^{m} x^{(i)}, \quad \hat{\sigma}^2_{\mathrm{MLE}} = \frac{1}{m}\sum_{i=1}^{m}(x^{(i)} - \hat{\mu})^2
$$
> **Readable form:** MLE mean = sample mean; MLE variance = sample variance (with $1/m$ denominator).

```python
import numpy as np
from scipy import stats

data = np.random.normal(loc=3.0, scale=2.0, size=500)

mu_mle = data.mean()
sigma2_mle = ((data - mu_mle)**2).mean()  # MLE uses /m, not /(m-1)

# scipy uses MLE for fit (ddof=0 by default in .fit loc/scale)
mu_fit, sigma_fit = stats.norm.fit(data)

print(f"MLE μ: {mu_mle:.4f}, σ²: {sigma2_mle:.4f}")
print(f"scipy:   μ: {mu_fit:.4f}, σ: {sigma_fit:.4f}")
```

---

## MLE for Linear Regression = MSE

Model: $y^{(i)} = \mathbf{w}^\top \mathbf{x}^{(i)} + b + \epsilon^{(i)}$, with $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$.

Likelihood of $y^{(i)}$ given prediction $\hat{y}^{(i)} = \mathbf{w}^\top \mathbf{x}^{(i)} + b$:

$$
p(y^{(i)} \mid \mathbf{x}^{(i)}) = \mathcal{N}(y^{(i)}; \hat{y}^{(i)}, \sigma^2)
$$
> **Readable form:** Target is Gaussian around the model prediction.

NLL (ignoring constants):

$$
\mathcal{L} \propto \frac{1}{2\sigma^2}\sum_{i=1}^{m}(y^{(i)} - \hat{y}^{(i)})^2
$$
> **Readable form:** Negative log-likelihood ∝ sum of squared errors = MSE.

Minimizing MSE is MLE under Gaussian noise — not an arbitrary choice.

---

## MLE for Classification = Cross-Entropy

Model: $P(y = k \mid \mathbf{x}; \boldsymbol{\theta}) = \text{softmax}(\mathbf{z})_k$ where $\mathbf{z} = f(\mathbf{x}; \boldsymbol{\theta})$.

For one-hot label $\mathbf{y}$:

$$
\log P(\mathbf{y} \mid \mathbf{x}) = \sum_{k=1}^{K} y_k \log \hat{y}_k
$$
> **Readable form:** Log-likelihood = log predicted probability of true class.

NLL = cross-entropy ([Section 3.7](./section-07-kl-divergence-and-cross-entropy.md)). `nn.CrossEntropyLoss` in PyTorch implements Multinoulli MLE.

```python
import torch
import torch.nn as nn

# 3 classes, batch of 2
logits = torch.randn(2, 3, requires_grad=True)
targets = torch.tensor([0, 2])

criterion = nn.CrossEntropyLoss()
loss = criterion(logits, targets)
loss.backward()
print(f"NLL (cross-entropy) = {loss.item():.4f}")
```

---

## MLE vs MAP

**Maximum A Posteriori (MAP)** adds a prior $P(\boldsymbol{\theta})$:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\max_{\boldsymbol{\theta}} \log P(\mathcal{D} \mid \boldsymbol{\theta}) + \log P(\boldsymbol{\theta})
$$
> **Readable form:** MAP = maximize log-likelihood plus log-prior.

| Method | Objective | Regularization |
|--------|-----------|----------------|
| MLE | $\sum_i \log p(x^{(i)} \mid \boldsymbol{\theta})$ | None (can overfit) |
| MAP | MLE + $\log P(\boldsymbol{\theta})$ | Prior (e.g., L2 = Gaussian prior) |

See [Section 5.7](../chapter-05-machine-learning-basics/section-07-bayesian-statistics.md) for full Bayesian treatment.

---

## Properties of MLE (Asymptotic)

Goodfellow Chapter 5.5 develops (under regularity conditions):

1. **Consistency:** $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} \to \boldsymbol{\theta}_{\text{true}}$ as $m \to \infty$
2. **Asymptotic normality:** $\sqrt{m}(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} - \boldsymbol{\theta}_{\text{true}}) \to \mathcal{N}(0, \mathcal{I}^{-1})$ where $\mathcal{I}$ is the Fisher information matrix
3. **Asymptotic efficiency:** MLE achieves the lowest possible variance among unbiased estimators (in the large-data limit)

**Caveat:** With finite data and high-capacity models (deep nets), MLE can severely overfit — priors/regularization matter in practice.

---

## Conditional MLE (Supervised Learning)

For supervised pairs $(\mathbf{x}^{(i)}, y^{(i)})$, we maximize **conditional** likelihood:

$$
\hat{\boldsymbol{\theta}} = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^{m} \log p(y^{(i)} \mid \mathbf{x}^{(i)}; \boldsymbol{\theta})
$$
> **Readable form:** MLE on labels given inputs — standard supervised training.

This is **discriminative** learning: model $p(y \mid \mathbf{x})$ directly, not the joint $p(\mathbf{x}, y)$. Most deep classifiers are discriminative MLE estimators.

---

## Pitfalls of Naive MLE

1. **Overfitting with high capacity:** MLE memorizes training data without regularization.
2. **Misspecified model:** Wrong distribution assumption (MSE on non-Gaussian residuals) gives biased uncertainty.
3. **Class imbalance:** MLE on raw likelihood favors majority class — use class weights or balanced sampling.
4. **Numerical underflow:** Always work in log-space ([Chapter 04](../chapter-04-numerical-computation/README.md)).
5. **Multiple local maxima:** Non-convex neural network losses — MLE finds a local optimum, not global.

---

## Connection to Lab 03

[Lab 03](./section-lab-03-probability-and-information-theory.md) asks you to:
1. Fit a 1-D Gaussian via MLE (sample mean/variance)
2. Derive binary cross-entropy from Bernoulli MLE
3. Compute KL between two Gaussians analytically and numerically
4. Show minimizing cross-entropy = minimizing KL to empirical distribution

This section provides the theory; the lab makes it concrete.

---

## Key Takeaways

1. MLE maximizes the probability the model assigns to observed data.
2. Log-likelihood turns products into sums — essential for computation.
3. MSE = Gaussian MLE; cross-entropy = Bernoulli/Multinoulli MLE.
4. MLE minimizes KL divergence from empirical distribution to model.
5. MAP adds a log-prior term — regularization has a Bayesian interpretation.

---

## Reflection Questions

1. Derive the MLE formulas for Gaussian mean and variance from the log-likelihood.
2. Why is minimizing cross-entropy equivalent to MLE for classification?
3. What does it mean that MLE is "consistent" but deep nets still overfit?
4. How does L2 weight decay enter the MAP objective?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 3, 5.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Empirical Risk](../../GLOSSARY.md#empirical-risk)
- [Section 5.6 — Maximum Likelihood Estimation](../chapter-05-machine-learning-basics/section-06-maximum-likelihood-estimation.md)

---

**Next:** [Lab 03 — From Distributions to Loss Functions](./section-lab-03-probability-and-information-theory.md) | [Chapter 04 — Numerical Computation](../chapter-04-numerical-computation/README.md)



