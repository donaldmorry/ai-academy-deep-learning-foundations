# Section 5.7: Bayesian Statistics

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.6  
> **Prerequisites:** [Section 3.4](../chapter-03-probability-information-theory/section-04-bayes-rule.md); [Section 5.6](./section-06-maximum-likelihood-estimation.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**[Bayesian statistics](../../GLOSSARY.md#bayesian-statistics)** treats model parameters $\boldsymbol{\theta}$ as random variables with a **prior** distribution $P(\boldsymbol{\theta})$ encoding beliefs before seeing data. After observing dataset $\mathcal{D}$, [Bayes' rule](../../GLOSSARY.md#bayes-rule) yields the **posterior** $P(\boldsymbol{\theta} \mid \mathcal{D})$ — updated beliefs. Predictions integrate over posterior uncertainty rather than using a single point estimate.

Goodfellow Chapter 5.6 bridges frequentist MLE/MAP to full Bayesian inference and explains why exact Bayesian neural networks are intractable — motivating approximations used throughout modern deep learning.

---

## Bayesian Learning Pipeline

$$
P(\boldsymbol{\theta} \mid \mathcal{D}) = \frac{P(\mathcal{D} \mid \boldsymbol{\theta})\, P(\boldsymbol{\theta})}{P(\mathcal{D})}
$$
> **Readable form:** Posterior ∝ likelihood × prior.

**Predictive distribution** for new input $\mathbf{x}^*$:

$$
P(y^* \mid \mathbf{x}^*, \mathcal{D}) = \int P(y^* \mid \mathbf{x}^*, \boldsymbol{\theta})\, P(\boldsymbol{\theta} \mid \mathcal{D})\, d\boldsymbol{\theta}
$$
> **Readable form:** Prediction = average of model outputs weighted by posterior over parameters.

This averages over **epistemic uncertainty** (uncertainty about $\boldsymbol{\theta}$), not just aleatoric noise.

---

## MAP as Approximate Bayesian Inference

**Maximum A Posteriori** finds the posterior mode:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\max_{\boldsymbol{\theta}} \underbrace{\log P(\mathcal{D} \mid \boldsymbol{\theta})}_{\text{log-likelihood}} + \underbrace{\log P(\boldsymbol{\theta})}_{\text{log-prior}}
$$
> **Readable form:** MAP = MLE plus log-prior penalty.

| Prior $P(\boldsymbol{\theta})$ | Regularizer |
|-------------------------------|-------------|
| $\mathcal{N}(0, \sigma^2 I)$ | L2 weight decay |
| $\text{Laplace}(0, b)$ | L1 |
| Not used | Pure MLE |

MAP is not full Bayesian inference — it returns one point, discarding posterior shape.

---

## Conjugate Priors

When prior and posterior share the same functional form, updating is closed-form:

**Beta-Bernoulli:** $\text{Beta}(\alpha, \beta)$ prior + binary observations → $\text{Beta}(\alpha + n_1, \beta + n_0)$ posterior.

**Gaussian-Gaussian:** Gaussian prior on $\mu$ + Gaussian data → Gaussian posterior on $\mu$.

```python
import numpy as np
from scipy import stats

# Prior: weights should be near 0, σ=1
prior_mean, prior_std = 0.0, 1.0
data = np.array([0.3, 0.5, 0.4, 0.6, 0.45])  # observed "weights"
data_std = 0.1  # known noise

# Gaussian-Gaussian conjugate update for mean
n = len(data)
post_precision = 1/prior_std**2 + n/data_std**2
post_std = 1/np.sqrt(post_precision)
post_mean = post_std**2 * (prior_mean/prior_std**2 + data.sum()/data_std**2)

print(f"Prior:  N({prior_mean}, {prior_std}²)")
print(f"Posterior: N({post_mean:.3f}, {post_std:.3f}²)")
```

---

## Why Exact Bayesian Neural Networks Are Hard

For neural networks, $P(\boldsymbol{\theta} \mid \mathcal{D})$ is:
- High-dimensional (millions of parameters)
- Multimodal (many equivalent solutions)
- Intractable to normalize ($P(\mathcal{D})$ requires integrating over all weights)

**Approximations used in practice:**

| Method | Idea |
|--------|------|
| MAP / weight decay | Single posterior mode |
| Dropout at test time | Cheap ensemble |
| MC Dropout | Approximate Bayesian inference |
| Variational inference | Optimize $q(\boldsymbol{\theta})$ ≈ posterior ([Chapter 19](../chapter-19-approximate-inference/README.md)) |
| SWAG / deep ensembles | Sample around trained weights |

---

## Bayesian vs Frequentist Perspective

| Aspect | Frequentist | Bayesian |
|--------|-------------|----------|
| Parameters | Fixed unknown | Random variables |
| Data | Random sample | Fixed after observation |
| Uncertainty | Confidence intervals | Credible intervals |
| Regularization | Penalty term | Prior distribution |
| Prediction | Point estimate | Posterior predictive |

Both produce useful models. Bayesian framing clarifies what regularization *means*.

---

## Full Predictive Distribution Example

For regression with posterior over $\mathbf{w}$:

$$
P(y^* \mid \mathbf{x}^*, \mathcal{D}) = \mathcal{N}(y^*; \mathbf{w}_{\text{MAP}}^\top \mathbf{x}^*, \sigma^2 + \mathbf{x}^{*\top}\boldsymbol{\Sigma}_{\text{post}}\mathbf{x}^*)
$$
> **Readable form:** Predictive variance = noise variance plus uncertainty from weight posterior.

Wider predictive intervals when $\mathbf{x}^*$ is far from training data — honest uncertainty quantification.

---

## Common Mistakes

1. **Calling MAP "Bayesian inference"** — it's a point approximation.
2. **Using improper priors without care** — may not yield valid posterior.
3. **Ignoring posterior multimodality** — MAP may miss important modes.
4. **Confusing credible and confidence intervals** — different interpretations.
5. **Expecting exact Bayesian inference at ResNet scale** — approximations required.

---

## Key Takeaways

1. Bayesian learning: prior + likelihood → posterior via Bayes' rule.
2. Predictions integrate over posterior — quantifies epistemic uncertainty.
3. MAP = MLE + log-prior; L2 regularization = Gaussian prior.
4. Exact Bayesian neural networks are intractable; use VI, ensembles, or dropout.
5. Bayesian framing makes regularization and uncertainty principled.

---

## Beta-Bernoulli: Full Bayesian Update

For binary outcomes with $\text{Beta}(\alpha, \beta)$ prior on $\phi = P(y=1)$:

$$
P(\phi \mid \mathcal{D}) = \text{Beta}(\alpha + n_1,\; \beta + n_0)
$$
> **Readable form:** Posterior Beta parameters = prior parameters plus count of ones and zeros.

```python
import numpy as np
from scipy import stats

alpha_prior, beta_prior = 2, 2  # weakly informative prior centered at 0.5
data = np.array([1, 0, 0, 1, 1, 0, 1, 1, 0, 1])
n1, n0 = data.sum(), len(data) - data.sum()

posterior = stats.beta(alpha_prior + n1, beta_prior + n0)
phi_map = (alpha_prior + n1 - 1) / (alpha_prior + beta_prior + n1 + n0 - 2)

print(f"Posterior mean: {posterior.mean():.3f}")
print(f"MAP estimate:     {phi_map:.3f}")
print(f"95% credible interval: {posterior.ppf([0.025, 0.975])}")
```

Compare to MLE $\hat{\phi} = n_1 / (n_1 + n_0)$ — the posterior shrinks toward the prior when data is scarce.

---

## MC Dropout: Approximate Predictive Uncertainty

Run dropout at **inference** multiple times and average predictions — cheap approximate Bayesian inference (Gal & Ghahramani):

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MCDropoutNet(nn.Chapter):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 32)
        self.fc2 = nn.Linear(32, 2)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

model = MCDropoutNet()
model.train()  # keep dropout active at test time
x = torch.randn(1, 10)

samples = [F.softmax(model(x), dim=-1).detach() for _ in range(50)]
mean_pred = torch.stack(samples).mean(0)
uncertainty = torch.stack(samples).std(0)
print(f"Mean probs: {mean_pred}, Std: {uncertainty}")
```

High variance across samples signals **epistemic uncertainty** — the model is unsure about $\boldsymbol{\theta}$.

---

## Reflection Questions

1. What is the difference between a credible interval and a confidence interval?
2. When does MAP exactly equal MLE?
3. Why is the posterior over neural network weights multimodal?
4. How does weight decay strength relate to prior variance?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Bayesian Statistics](../../GLOSSARY.md#bayesian-statistics)

---

**Next:** [Section 5.8 — Supervised Learning Algorithms](./section-08-supervised-learning-algorithms.md)



