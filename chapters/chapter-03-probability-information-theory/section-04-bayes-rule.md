# Section 3.4: Bayes' Rule

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3.11  
> **Prerequisites:** [Section 3.2](./section-02-random-variables.md); [Course 2, Chapter 12](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-12-quantifying-uncertainty/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Bayes' rule** (also called [Bayes' theorem](../../GLOSSARY.md#bayes-rule)) answers the question every learning system faces: *how should I update my beliefs after seeing new evidence?* We often know the forward direction — how likely symptoms are given a disease, or how likely pixels are given "cat" — but need the reverse: how likely is the disease (or class) given what we observed?

Bayes' rule inverts conditional probabilities using the marginal as a normalizing constant:

$$
P(y \mid x) = \frac{P(x \mid y)\, P(y)}{P(x)}
$$
> **Readable form:** Posterior = (likelihood × prior) / evidence.

The four terms have standard names in machine learning:

| Term | Name | Role |
|------|------|------|
| $P(y \mid x)$ | **Posterior** | What we want after seeing data $x$ |
| $P(x \mid y)$ | **Likelihood** | How well hypothesis $y$ explains observation $x$ |
| $P(y)$ | **Prior** | Belief about $y$ before seeing $x$ |
| $P(x)$ | **Evidence** (marginal) | Normalizer ensuring posterior sums/integrates to 1 |

---

## Deriving Bayes' Rule

From the definition of conditional probability:

$$
P(y \mid x) = \frac{P(x, y)}{P(x)} \quad \text{and} \quad P(x \mid y) = \frac{P(x, y)}{P(y)}
$$
> **Readable form:** Both conditionals share the same joint $P(x,y)$ in the numerator.

Equating the joint expressions and rearranging:

$$
P(y \mid x) = \frac{P(x \mid y)\, P(y)}{P(x)}
$$
> **Readable form:** The expression assigns probability to the event or value using the stated model assumptions.

The evidence $P(x)$ is often computed by marginalizing over all hypotheses:

$$
P(x) = \sum_y P(x \mid y)\, P(y) \quad \text{(discrete)} \qquad P(x) = \int P(x \mid y)\, P(y)\, dy \quad \text{(continuous)}
$$
> **Readable form:** Evidence = weighted average of likelihoods, weights = prior.

We rarely need $P(y)$ in advance — we can always compute $P(x)$ from the likelihood and prior.

---

## The Medical Test Intuition

A classic illustration: a disease affects 1% of the population. A test is 99% sensitive ($P(\text{+} \mid \text{disease}) = 0.99$) and 99% specific ($P(\text{-} \mid \text{healthy}) = 0.99$). You test positive. What is $P(\text{disease} \mid \text{+})$?

```python
def bayes_posterior(prior, likelihood, p_evidence=None):
    """
    Compute P(hypothesis | data) via Bayes' rule.
    For binary hypothesis: pass scalars.
    """
    if p_evidence is None:
        # P(data) = P(data|H)*P(H) + P(data|¬H)*P(¬H)
        p_evidence = likelihood * prior + (1 - likelihood) * (1 - prior)  # simplified
    return (likelihood * prior) / p_evidence

# More careful version for medical test:
p_disease = 0.01
p_pos_given_disease = 0.99
p_pos_given_healthy = 0.01  # 1 - specificity

p_pos = p_pos_given_disease * p_disease + p_pos_given_healthy * (1 - p_disease)
p_disease_given_pos = (p_pos_given_disease * p_disease) / p_pos

print(f"P(disease | positive test) = {p_disease_given_pos:.1%}")
# Surprising answer: ~50%, not 99%!
```

> **Readable form:** Despite a 99% accurate test, a positive result only means ~50% chance of disease because the base rate is so low.

**Section:** The **prior** matters enormously when evidence is weak or base rates are extreme. Ignoring $P(y)$ leads to systematically wrong conclusions.

---

## Bayes' Rule in Classification

For class label $y \in \{1,\ldots,k\}$ and features $\mathbf{x}$, the optimal classifier (minimizing misclassification rate) chooses:

$$
\hat{y} = \arg\max_y P(y \mid \mathbf{x}) = \arg\max_y P(\mathbf{x} \mid y)\, P(y)
$$
> **Readable form:** Predict the class with highest posterior = likelihood × prior.

Since $P(\mathbf{x})$ is the same for all classes, we can drop it:

$$
\hat{y} = \arg\max_y \underbrace{P(\mathbf{x} \mid y)}_{\text{likelihood}} \cdot \underbrace{P(y)}_{\text{prior}}
$$
> **Readable form:** The expression assigns probability to the event or value using the stated model assumptions.

**Naive Bayes** assumes features are conditionally independent given $y$:

$$
P(\mathbf{x} \mid y) = \prod_{j=1}^{n} P(x_j \mid y)
$$
> **Readable form:** Likelihood factors into per-feature terms — tractable even in high dimensions.

See [Course 1, Naive Bayes](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-04-text-classification/section-04-naive-bayes-for-text.md) and [Course 2, Chapter 12](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-12-quantifying-uncertainty/section-06-naive-bayes-classifier.md).

---

## Bayes' Rule for Parameters (Learning)

In [Bayesian statistics](../../GLOSSARY.md#bayesian-statistics), model parameters $\boldsymbol{\theta}$ are random variables. Given dataset $\mathcal{D}$:

$$
P(\boldsymbol{\theta} \mid \mathcal{D}) = \frac{P(\mathcal{D} \mid \boldsymbol{\theta})\, P(\boldsymbol{\theta})}{P(\mathcal{D})}
$$
> **Readable form:** Posterior over weights = likelihood of data given weights × prior over weights / evidence.

- $P(\boldsymbol{\theta})$: **prior** — encodes beliefs before training (e.g., weights should be small)
- $P(\mathcal{D} \mid \boldsymbol{\theta})$: **likelihood** — how well parameters explain data
- $P(\boldsymbol{\theta} \mid \mathcal{D})$: **posterior** — updated beliefs after training

**Maximum A Posteriori (MAP)** estimation picks the posterior mode:

$$
\hat{\boldsymbol{\theta}}_{\text{MAP}} = \arg\max_{\boldsymbol{\theta}} \log P(\mathcal{D} \mid \boldsymbol{\theta}) + \log P(\boldsymbol{\theta})
$$
> **Readable form:** MAP = maximize log-likelihood plus log-prior.

L2 weight decay + MSE loss = MAP with Gaussian prior ([Section 5.7](../chapter-05-machine-learning-basics/section-07-bayesian-statistics.md)).

---

## The Evidence and Why It Is Hard

The evidence $P(\mathcal{D}) = \int P(\mathcal{D} \mid \boldsymbol{\theta})\, P(\boldsymbol{\theta})\, d\boldsymbol{\theta}$ integrates over all possible parameter settings. For neural networks with millions of parameters, this integral is **intractable** — we cannot compute it exactly.

This motivates:
- **MAP** — point estimate, ignores uncertainty
- **Variational inference** — approximate posterior with tractable $q(\boldsymbol{\theta})$ ([Chapter 19](../chapter-19-approximate-inference/README.md))
- **MCMC** — sample from posterior ([Chapter 17](../chapter-17-monte-carlo-methods/README.md))
- **Dropout at test time** — cheap approximate Bayesian inference ([Chapter 07](../chapter-07-regularization/README.md))

---

## Worked Example: Beta-Bernoulli Conjugacy

A **conjugate prior** is one where posterior has the same functional form as prior — enabling closed-form updates.

For Bernoulli data with unknown $\phi$, use **Beta** prior $\text{Beta}(\alpha, \beta)$:

$$
P(\phi) \propto \phi^{\alpha-1}(1-\phi)^{\beta-1}
$$
> **Readable form:** The expression assigns probability to the event or value using the stated model assumptions.

After observing $n_1$ successes and $n_0$ failures:

$$
P(\phi \mid \text{data}) = \text{Beta}(\alpha + n_1,\; \beta + n_0)
$$
> **Readable form:** Posterior Beta parameters = prior parameters + observed counts.

```python
import numpy as np
from scipy import stats

# Prior: Beta(2, 2) — mildly centered at 0.5
alpha, beta = 2, 2
data = [1, 1, 0, 1, 1, 1, 0, 1]  # 6 heads, 2 tails
n1, n0 = sum(data), len(data) - sum(data)

posterior = stats.beta(alpha + n1, beta + n0)
print(f"Prior mean:  {stats.beta(alpha, beta).mean():.3f}")
print(f"Posterior mean: {posterior.mean():.3f}")
print(f"95% credible interval: {posterior.interval(0.95)}")
```

---

## PyTorch: Bayesian Logistic Regression Sketch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BayesianLogisticRegression(nn.Chapter):
    """Point estimate with L2 prior ≈ Gaussian MAP."""
    def __init__(self, n_features, prior_sigma=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_features))
        self.bias = nn.Parameter(torch.zeros(1))
        self.prior_sigma = prior_sigma

    def forward(self, x):
        return torch.sigmoid(x @ self.weight + self.bias)

    def map_loss(self, x, y):
        # Negative log-likelihood (Bernoulli)
        p = self.forward(x)
        nll = F.binary_cross_entropy(p, y)
        # Negative log-prior (Gaussian on weights) ∝ ||w||²
        prior_term = 0.5 * (self.weight ** 2).sum() / self.prior_sigma**2
        return nll + prior_term
```

---

## Common Mistakes

1. **Ignoring the base rate** — high test accuracy does not imply high posterior if disease is rare.
2. **Confusing $P(x \mid y)$ and $P(y \mid x)$** — the prosecutor's fallacy in legal contexts.
3. **Treating MAP as full Bayesian inference** — MAP gives a point, not uncertainty quantification.
4. **Using an improper prior without understanding consequences** — some priors do not integrate to 1.
5. **Assuming naive Bayes independence holds** — correlated features distort posteriors.

---

## Connection to Deep Learning

| Application | Bayesian role |
|-------------|---------------|
| Classification | Posterior $P(y \mid \mathbf{x})$ via softmax |
| Regularization | Prior $P(\boldsymbol{\theta})$ via weight decay |
| Generative models | Joint $P(\mathbf{x}, y)$ factorized via Bayes |
| Uncertainty estimation | Full posterior or approximations |
| Active learning | Pick $x$ that maximizes information gain |

Bayes' rule is the single equation that connects priors, likelihoods, and posteriors across all of these.

---

## Key Takeaways

1. Bayes' rule inverts conditionals: posterior ∝ likelihood × prior.
2. The evidence normalizes but is often intractable for large models.
3. Medical-test arithmetic shows priors dominate when base rates are extreme.
4. MAP estimation adds a log-prior term to the training objective.
5. Conjugate pairs (Beta-Bernoulli, Gaussian-Gaussian) enable closed-form updates.

---

## Reflection Questions

1. Why is $P(\text{disease} \mid +)$ only ~50% despite a 99% accurate test?
2. How does L2 regularization enter the MAP objective via a Gaussian prior?
3. What makes the evidence $P(\mathcal{D})$ intractable for neural networks?
4. When would you prefer full posterior inference over MAP?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 3.11. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Bayes' Rule](../../GLOSSARY.md#bayes-rule)
- Course 2 — [Section 12.5: Bayes' Rule Applications](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-12-quantifying-uncertainty/section-05-bayes-rule-applications.md)

---

**Next:** [Section 3.5 — Expectation and Variance](./section-05-expectation-and-variance.md)



