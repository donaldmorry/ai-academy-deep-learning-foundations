# Section 3.7: KL Divergence and Cross-Entropy

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3.13  
> **Prerequisites:** [Section 3.6](./section-06-information-theory.md); [Section 3.3](./section-03-common-distributions.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Training a classifier is not magic — it is minimizing the **[cross-entropy](../../GLOSSARY.md#cross-entropy)** between the model's predicted distribution $Q$ and the true label distribution $P$. Cross-entropy decomposes into the irreducible **[entropy](../../GLOSSARY.md#entropy)** of $P$ plus the **[KL divergence](../../GLOSSARY.md#kl-divergence)** $D_{\mathrm{KL}}(P \| Q)$, which measures the extra coding cost of using a code designed for $Q$ when data actually comes from $P$.

Every `CrossEntropyLoss` call in PyTorch is an instance of this identity. Understanding it turns loss curves from black-box numbers into information-theoretic quantities.

---

## Kullback-Leibler Divergence

For distributions $P$ and $Q$ over the same random variable $x$:

$$
D_{\mathrm{KL}}(P \| Q) = \mathbb{E}_{x \sim P}\left[\log \frac{P(x)}{Q(x)}\right] = \mathbb{E}_P[\log P(x)] - \mathbb{E}_P[\log Q(x)]
$$
> **Readable form:** KL divergence = average log-ratio of true probability to approximate probability, measured under the true distribution.

**Not a metric:** KL is non-negative ($D_{\mathrm{KL}} \geq 0$, equals 0 iff $P = Q$ almost everywhere) but **not symmetric**:

$$
D_{\mathrm{KL}}(P \| Q) \neq D_{\mathrm{KL}}(Q \| P)
$$
> **Readable form:** Penalizes $Q$ being small where $P$ is large much more harshly than the reverse — "mode-covering" vs "mode-seeking" behavior in generative models.

**Analogy:** If $P$ is the true map of a city and $Q$ is your tourist guide, $D_{\mathrm{KL}}(P \| Q)$ punishes you heavily for assigning low probability to neighborhoods that actually exist.

```python
import numpy as np

def kl_divergence(p, q, eps=1e-10):
    """KL(P || Q) for discrete distributions p, q."""
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return np.sum(p * np.log(p / q))

p = np.array([0.7, 0.2, 0.1])
q_good = np.array([0.65, 0.25, 0.10])
q_bad  = np.array([0.34, 0.33, 0.33])  # uniform — ignores structure

print(f"KL(P || Q_good) = {kl_divergence(p, q_good):.4f}")
print(f"KL(P || Q_bad)  = {kl_divergence(p, q_bad):.4f}")
print(f"KL(Q_good || P) = {kl_divergence(q_good, p):.4f}")  # different!
```

---

## Cross-Entropy

The **cross-entropy** between $P$ and $Q$:

$$
H(P, Q) = -\mathbb{E}_{x \sim P}[\log Q(x)] = H(P) + D_{\mathrm{KL}}(P \| Q)
$$
> **Readable form:** Cross-entropy = entropy of $P$ plus KL divergence from $Q$ to $P$.

When $P$ is fixed (empirical label distribution), $H(P)$ is constant w.r.t. model parameters. **Minimizing cross-entropy is equivalent to minimizing KL divergence** to the empirical distribution.

For discrete $P$ and $Q$:

$$
H(P, Q) = -\sum_x P(x) \log Q(x)
$$
> **Readable form:** Cross-entropy = negative sum of $P(x) \times \log Q(x)$ over all outcomes.

---

## Binary Cross-Entropy from Bernoulli MLE

**Setup:** label $y \in \{0, 1\}$, model predicts $\hat{y} = \sigma(z) \in (0,1)$ as $P(y=1)$.

Bernoulli log-likelihood for one example:

$$
\log P(y \mid \hat{y}) = y \log \hat{y} + (1-y)\log(1-\hat{y})
$$
> **Readable form:** Log-probability = log of predicted probability assigned to the true label.

Negative log-likelihood (loss):

$$
L = -\left[y \log \hat{y} + (1-y)\log(1-\hat{y})\right]
$$
> **Readable form:** Binary cross-entropy = negative log-likelihood of Bernoulli model.

This is cross-entropy where $P$ is the one-hot true label and $Q$ is the model's Bernoulli.

```python
import torch
import torch.nn.functional as F

y_true = torch.tensor([1.0, 0.0, 1.0, 0.0])
y_pred = torch.tensor([0.9, 0.1, 0.6, 0.8])  # last two: wrong-ish

# PyTorch BCE
bce = F.binary_cross_entropy(y_pred, y_true)

# Manual NLL
manual = -(y_true * torch.log(y_pred) + (1 - y_true) * torch.log(1 - y_pred)).mean()
print(f"BCE = {bce.item():.4f}, manual = {manual.item():.4f}")
```

---

## Categorical Cross-Entropy from Multinoulli MLE

For $k$-class classification with one-hot label $\mathbf{y}$ and softmax output $\hat{\mathbf{y}}$:

$$
L = -\sum_{j=1}^{k} y_j \log \hat{y}_j
$$
> **Readable form:** Loss = negative log of predicted probability for the true class.

Since only one $y_j = 1$:

$$
L = -\log \hat{y}_{\text{true class}}
$$
> **Readable form:** Cross-entropy loss penalizes the model by the negative log probability assigned to the true class.

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.1],
                       [0.5, 3.0, 0.2]])
labels = torch.tensor([0, 1])  # class indices

# PyTorch combines log-softmax + NLL for numerical stability
loss = F.cross_entropy(logits, labels)

# Manual (unstable for large logits — use log_softmax!)
log_probs = F.log_softmax(logits, dim=-1)
manual = -(log_probs[range(2), labels]).mean()
print(f"Cross-entropy = {loss.item():.4f}")
```

Always pair `log_softmax` with NLL, or use `F.cross_entropy` directly ([Section 4.5](../chapter-04-numerical-computation/section-05-numerically-stable-softmax.md)).

---

## KL Divergence in Generative Models

**VAEs** minimize:

$$
D_{\mathrm{KL}}(q(\mathbf{z} \mid \mathbf{x}) \| p(\mathbf{z}))
$$
> **Readable form:** KL between encoder distribution and prior — regularizes latent codes.

**GANs** (implicitly) minimize Jensen-Shannon divergence; **forward KL** vs **reverse KL** choice affects mode coverage:

| Direction | Behavior | Tendency |
|-----------|----------|----------|
| $D_{\mathrm{KL}}(P_{\text{data}} \| P_{\text{model}})$ | Mode-covering | Model spreads to cover all data modes |
| $D_{\mathrm{KL}}(P_{\text{model}} \| P_{\text{data}})$ | Mode-seeking | Model concentrates on few modes |

---

## Analytical KL: Two Gaussians

For $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ and $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ in $\mathbb{R}^d$:

$$
D_{\mathrm{KL}}(\mathcal{N}_1 \| \mathcal{N}_2) = \frac{1}{2}\left[\log\frac{|\boldsymbol{\Sigma}_2|}{|\boldsymbol{\Sigma}_1|} - d + \mathrm{tr}(\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\Sigma}_1) + (\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1)^\top \boldsymbol{\Sigma}_2^{-1}(\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1)\right]
$$
> **Readable form:** Closed-form KL between Gaussians depends on mean difference and covariance mismatch.

Univariate case ($\sigma_1^2, \sigma_2^2$):

$$
D_{\mathrm{KL}} = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
$$
> **Readable form:** KL between two one-dimensional Gaussians grows when their variances differ or their means move apart.

```python
import numpy as np

def kl_gaussian_1d(mu1, sigma1, mu2, sigma2):
    return (np.log(sigma2/sigma1) 
            + (sigma1**2 + (mu1-mu2)**2) / (2*sigma2**2) 
            - 0.5)

print(f"KL(N(0,1) || N(0,1)) = {kl_gaussian_1d(0,1,0,1):.6f}")  # ≈ 0
print(f"KL(N(0,1) || N(1,1)) = {kl_gaussian_1d(0,1,1,1):.4f}")  # > 0
```

---

## Label Smoothing as Cross-Entropy Regularization

Instead of hard one-hot targets $(0, 0, 1, 0)$, use smoothed targets $(\varepsilon/k, \varepsilon/k, 1-\varepsilon+\varepsilon/k, \varepsilon/k)$.

This increases target entropy, preventing the model from becoming overconfident. It is equivalent to adding a uniform mixture to $P$ in the cross-entropy — a form of regularization used in ImageNet training and transformers.

```python
import torch
import torch.nn.functional as F

num_classes = 10
label = 3
smooth = 0.1

# Hard target
target_hard = F.one_hot(torch.tensor(label), num_classes).float()
# Smoothed target
target_smooth = target_hard * (1 - smooth) + smooth / num_classes

logits = torch.randn(1, num_classes)
loss_hard = -(target_hard * F.log_softmax(logits, -1)).sum()
loss_smooth = -(target_smooth * F.log_softmax(logits, -1)).sum()
print(f"Hard: {loss_hard:.3f}, Smoothed: {loss_smooth:.3f}")
```

---

## Common Mistakes

1. **Using `log` then `softmax` separately** — compute `log_softmax` in one stable pass.
2. **Confusing $D_{\mathrm{KL}}(P \| Q)$ and $D_{\mathrm{KL}}(Q \| P)$** — direction matters, especially in VAEs.
3. **Applying sigmoid + BCEWithLogits separately** — use `BCEWithLogitsLoss` for numerical stability.
4. **Ignoring class imbalance** — unweighted cross-entropy treats rare classes equally in the gradient.
5. **Reporting cross-entropy without noting log base** — nats vs bits changes absolute values.

---

## Connection to Maximum Likelihood

Minimizing cross-entropy on one-hot labels = maximizing Multinoulli log-likelihood = minimizing KL to empirical distribution. This chain links information theory, probability, and optimization into a single training principle ([Section 3.9](./section-09-maximum-likelihood.md)).

---

## Key Takeaways

1. $H(P,Q) = H(P) + D_{\mathrm{KL}}(P \| Q)$ — cross-entropy = entropy + KL.
2. KL is asymmetric and non-negative; zero iff distributions match.
3. Binary/categorical cross-entropy are negative log-likelihoods for Bernoulli/Multinoulli.
4. Use `F.cross_entropy` / `BCEWithLogitsLoss` for stable implementations.
5. KL direction matters in generative modeling (mode-covering vs mode-seeking).

---

## Reflection Questions

1. Why is KL divergence not a true distance metric?
2. Derive binary cross-entropy from Bernoulli NLL step by step.
3. When $P$ is one-hot, what does cross-entropy reduce to?
4. Why does label smoothing increase the minimum achievable cross-entropy?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 3.13. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: KL Divergence](../../GLOSSARY.md#kl-divergence) | [Cross-Entropy](../../GLOSSARY.md#cross-entropy)
- [Section 4.5 — Numerically Stable Softmax](../chapter-04-numerical-computation/section-05-numerically-stable-softmax.md)

---

**Next:** [Section 3.8 — Structured Probabilistic Models](./section-08-structured-probabilistic-models.md)


