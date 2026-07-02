# Section 3.3: Common Distributions

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3.9  
> **Prerequisites:** [Section 3.2](./section-02-random-variables.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

A handful of **probability distributions** appear so often in machine learning that memorizing their shapes, parameters, and loss-function connections pays immediate dividends. Goodfellow's Chapter 3.9 catalogs the distributions that deep learning practitioners encounter daily: Bernoulli and Multinoulli for classification, Gaussian for regression and weight priors, Laplace for sparse models, and mixture models for multimodal data.

Each distribution is a template: specify parameters, get a valid [PMF](../../GLOSSARY.md#pmf) or [PDF](../../GLOSSARY.md#pdf), sample data, compute likelihoods. Choosing the right distribution is choosing an assumption about how your data was generated.

---

## Bernoulli Distribution

The **Bernoulli distribution** models a single binary outcome — coin flip, click/no-click, sick/healthy. One parameter $\phi \in [0,1]$ gives the probability of "success" ($x=1$):

$$
P(x; \phi) = \phi^x (1-\phi)^{1-x}
$$
> **Readable form:** $P(x=1) = \phi$, $P(x=0) = 1-\phi$.

**Analogy:** A biased coin where $\phi$ is the weight on the "heads" side.

```python
import numpy as np

def bernoulli_pmf(x, phi):
    return phi**x * (1 - phi)**(1 - x)

phi = 0.7
for x in [0, 1]:
    print(f"P(x={x}) = {bernoulli_pmf(x, phi):.2f}")

# Sample 10,000 flips
samples = np.random.binomial(1, phi, size=10_000)
print(f"Empirical mean ≈ {samples.mean():.3f} (true φ = {phi})")
```

**Deep learning link:** Sigmoid output + binary cross-entropy = Bernoulli negative log-likelihood ([Section 3.7](./section-07-kl-divergence-and-cross-entropy.md)).

---

## Multinoulli (Categorical) Distribution

The **Multinoulli** (or **categorical**) distribution generalizes Bernoulli to $k$ classes. Parameter vector $\boldsymbol{\phi} \in [0,1]^k$ with $\sum_i \phi_i = 1$:

$$
P(x; \boldsymbol{\phi}) = \prod_{i=1}^{k} \phi_i^{\mathbb{1}[x=i]}
$$
> **Readable form:** Probability of class $i$ = $\phi_i$; only one class is active per trial.

One-hot encoding makes this concrete: if $x$ is the one-hot vector with a 1 in position $j$, then $P(x) = \phi_j$.

**Deep learning link:** [Softmax](../../GLOSSARY.md#softmax) outputs + categorical cross-entropy = Multinoulli NLL ([Section 6.7](../chapter-06-deep-feedforward-networks/section-07-softmax-and-multinomial-outputs.md)).

---

## Gaussian (Normal) Distribution

The **Gaussian** (or **normal**) distribution is the most important continuous distribution in ML. Univariate form with mean $\mu$ and standard deviation $\sigma$:

$$
\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$
> **Readable form:** Bell curve centered at $\mu$, spread controlled by $\sigma$; taller and narrower when $\sigma$ is small.

**Multivariate Gaussian** for vector $\mathbf{x} \in \mathbb{R}^n$:

$$
\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{n/2}|\boldsymbol{\Sigma}|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)
$$
> **Readable form:** Multidimensional bell curve; $\boldsymbol{\mu}$ is center, $\boldsymbol{\Sigma}$ (covariance matrix) controls shape and orientation.

```python
import numpy as np
import matplotlib.pyplot as plt

mu, sigma = 0.0, 1.0
x = np.linspace(-4, 4, 200)
pdf = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2)

# 68-95-99.7 rule: ~68% within 1σ
samples = np.random.normal(mu, sigma, 10_000)
within_1sigma = np.mean(np.abs(samples - mu) <= sigma)
print(f"Fraction within 1σ: {within_1sigma:.3f} (theory: 0.683)")
```

**Deep learning links:**
- MSE loss ↔ Gaussian noise on targets (maximizing likelihood)
- Weight decay ↔ Gaussian prior on weights (MAP estimation, [Section 5.7](../chapter-05-machine-learning-basics/section-07-bayesian-statistics.md))
- VAE latent spaces are often Gaussian ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md))

---

## Exponential and Laplace Distributions

The **Exponential distribution** models waiting times between events:

$$
p(x; \lambda) = \lambda \exp(-\lambda x), \quad x \geq 0
$$
> **Readable form:** Decaying density from zero; rate parameter $\lambda$ controls how quickly probability drops.

The **Laplace distribution** (double exponential) has heavier tails than Gaussian:

$$
\text{Laplace}(x; \mu, b) = \frac{1}{2b} \exp\left(-\frac{|x-\mu|}{b}\right)
$$
> **Readable form:** Sharp peak at $\mu$, exponential decay on both sides; $b$ controls spread.

**Deep learning link:** L1 regularization corresponds to a Laplace prior on weights, encouraging **sparsity** (many weights driven to exactly zero). L2 corresponds to Gaussian prior ([Chapter 07](../chapter-07-regularization/README.md)).

---

## The Dirac Delta and Empirical Distribution

The **Dirac delta** $\delta(x)$ is a "distribution" concentrated at a single point — probability 1 at $x=0$, zero elsewhere. Not a function in the usual sense, but essential for describing deterministic outcomes and empirical distributions.

The **empirical distribution** over dataset $\{x^{(1)}, \ldots, x^{(m)}\}$ places mass $1/m$ on each observed point:

$$
\hat{p}(x) = \frac{1}{m} \sum_{i=1}^{m} \delta(x - x^{(i)})
$$
> **Readable form:** Empirical distribution = uniform probability over training points only.

Training by minimizing loss on the training set is equivalent to minimizing expected loss under the empirical distribution — the foundation of [empirical risk](../../GLOSSARY.md#empirical-risk) minimization ([Section 5.1](../chapter-05-machine-learning-basics/section-01-learning-algorithms.md)).

---

## Mixture Distributions

A **mixture model** combines several component distributions with mixing weights. For $k$ components:

$$
P(x) = \sum_{i=1}^{k} c_i\, P^{(i)}(x), \quad c_i \geq 0,\; \sum_i c_i = 1
$$
> **Readable form:** Total density = weighted sum of $k$ simpler distributions.

**Gaussian Mixture Model (GMM):** each component is a Gaussian. GMMs can approximate arbitrary densities and model multimodal data (e.g., two distinct clusters of customers).

```python
import numpy as np

# 2-component Gaussian mixture: 70% from N(-2, 0.5), 30% from N(3, 1)
def sample_gmm(n, weights, mus, sigmas):
    components = np.random.choice(len(weights), size=n, p=weights)
    samples = np.array([np.random.normal(mus[k], sigmas[k]) for k in components])
    return samples

samples = sample_gmm(5000, [0.7, 0.3], [-2.0, 3.0], [0.5, 1.0])
print(f"Sample mean: {samples.mean():.2f}, std: {samples.std():.2f}")
```

**Deep learning link:** Mixture Density Networks output GMM parameters; VAEs and diffusion models generalize the mixture idea to deep generative architectures.

---

## Useful Function Properties (Logistic and Softmax)

Goodfellow Section 3.10 introduces functions tightly coupled to distributions:

**Logistic sigmoid** — maps $\mathbb{R} \to (0,1)$, parameterizing Bernoulli $\phi$:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$
> **Readable form:** Sigmoid squashes any real number into a probability-like value between 0 and 1.

**Softmax** — maps $\mathbb{R}^k \to \Delta^{k-1}$ (probability simplex), parameterizing Multinoulli:

$$
\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$
> **Readable form:** Softmax converts $k$ real scores into $k$ nonnegative values that sum to 1.

Numerical stability of softmax is critical — see [Section 4.5](../chapter-04-numerical-computation/section-05-numerically-stable-softmax.md).

---

## Choosing a Distribution: A Practitioner's Guide

| Data type | Natural distribution | Typical loss |
|-----------|---------------------|--------------|
| Binary label | Bernoulli | Binary cross-entropy |
| Multi-class label | Multinoulli | Categorical cross-entropy |
| Real-valued target | Gaussian | MSE / MAE |
| Count data | Poisson | Poisson NLL |
| Heavy-tailed residuals | Laplace / Student-$t$ | L1 / robust losses |
| Multimodal continuous | Gaussian mixture | MDN NLL |

Mismatch between data and assumed distribution produces systematically wrong uncertainty estimates — not just suboptimal loss values.

---

## Common Mistakes

1. **Using Gaussian noise assumptions for bounded data** (e.g., probabilities, counts).
2. **Forgetting normalization constraints** on Multinoulli parameters ($\sum \phi_i = 1$).
3. **Confusing $\sigma$ (std) and $\sigma^2$ (variance)** in Gaussian formulas — a factor of 2 error in exponents.
4. **Treating mixture components as independent** when they share data points.
5. **Applying MSE without checking residual distribution** — if residuals are skewed, Gaussian MLE is misspecified.

---

## Worked Example: MSE as Gaussian MLE

Suppose targets $y^{(i)}$ are generated as $y = f(\mathbf{x}) + \epsilon$ with $\epsilon \sim \mathcal{N}(0, \sigma^2)$. The log-likelihood of parameters $\theta$ is:

$$
\log p(\mathbf{y} \mid \mathbf{X}; \theta) = -\frac{m}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{m}(y^{(i)} - f(\mathbf{x}^{(i)};\theta))^2
$$
> **Readable form:** Log-likelihood = constant minus sum of squared errors (scaled).

Maximizing log-likelihood w.r.t. $\theta$ is equivalent to minimizing MSE. This is not coincidence — it is the correct loss *if and only if* Gaussian noise is a good model of residuals.

---

## Key Takeaways

1. Bernoulli/Multinoulli underpin classification losses; Gaussian underpins MSE and weight decay.
2. Laplace priors encourage sparsity; Gaussian priors encourage small weights.
3. The empirical distribution connects training data to the loss we actually minimize.
4. Mixture models capture multimodality that single Gaussians cannot.
5. Choosing a distribution is stating a generative assumption — choose deliberately.

---

## Reflection Questions

1. Why does L1 regularization produce sparse weights while L2 does not?
2. If residuals are clearly non-Gaussian, what loss might you try instead of MSE?
3. How does a GMM with $k$ components relate to $k$-means clustering?
4. What distribution would you use for modeling the number of clicks per hour?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 3.9–3.10. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, Chapter 2.
- [GLOSSARY: Softmax](../../GLOSSARY.md#softmax)

---

**Next:** [Section 3.4 — Bayes' Rule](./section-04-bayes-rule.md)



