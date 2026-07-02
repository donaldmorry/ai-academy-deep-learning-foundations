# Section 3.6: Information Theory

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3.13  
> **Prerequisites:** [Section 3.5](./section-05-expectation-and-variance.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Information theory** quantifies how much we learn from an observation — or equivalently, how much uncertainty a probability distribution carries. Born from Claude Shannon's work on efficient communication over noisy channels, it now underpins loss functions, representation learning, and generative model evaluation throughout deep learning.

Goodfellow's guiding intuition: learning that an **unlikely** event occurred is highly informative; learning that a **likely** event occurred tells you almost nothing. "The sun rose this morning" needs no message; "there was a solar eclipse" is worth sending.

---

## Self-Information

The **self-information** (also called **surprisal**) of event $x$ is:

$$
I(x) = -\log P(x)
$$
> **Readable form:** Information content = negative log-probability; rare events carry more information.

We use natural log (units: **nats**). Base-2 log gives **bits** (or shannons); 1 nat = $\log_2(e) \approx 1.44$ bits.

**Analogy:** Self-information is the "surprise meter." A coin flip landing heads ($P=0.5$) yields $-\log 0.5 \approx 0.69$ nats. A lottery win ($P \approx 10^{-8}$) yields $\approx 18.4$ nats.

Properties Goodfellow requires (and $-\log P$ uniquely satisfies):

1. Likely events → low information; certain events ($P=1$) → zero information.
2. Unlikely events → high information.
3. Independent events → additive information: $I(x, y) = I(x) + I(y)$ if $x \perp y$.

```python
import numpy as np

def self_information(p):
    """Self-information in nats. p must be in (0, 1]."""
    return -np.log(p)

for event, p in [("fair coin heads", 0.5), ("rolled 6", 1/6), ("rare event", 1e-6)]:
    print(f"{event:20s}: I = {self_information(p):.2f} nats")
```

---

## Shannon Entropy

While self-information measures a single outcome, **[entropy](../../GLOSSARY.md#entropy)** measures the average information (or uncertainty) in an entire distribution:

$$
H(X) = \mathbb{E}_{x \sim P}[-\log P(x)] = -\sum_x P(x) \log P(x)
$$
> **Readable form:** Entropy = expected surprisal = average information needed to describe samples from $P$.

Also written $H(P)$. Entropy is measured in nats (natural log) or bits (log base 2).

**Binary entropy** for $P(X=1) = p$:

$$
H(p) = -p \log p - (1-p) \log(1-p)
$$
> **Readable form:** Binary entropy peaks at $p=0.5$ (maximum uncertainty) and drops to 0 at $p=0$ or $p=1$ (deterministic).

```python
import numpy as np
import matplotlib.pyplot as plt

def binary_entropy(p):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return -p * np.log(p) - (1 - p) * np.log(1 - p)

p_vals = np.linspace(0.001, 0.999, 200)
h_vals = binary_entropy(p_vals)

# Maximum at p=0.5
print(f"Max binary entropy = {binary_entropy(0.5):.4f} nats = {binary_entropy(0.5)/np.log(2):.4f} bits")

# Uniform over k outcomes: H = log(k)
k = 10
print(f"Uniform over {k} classes: H = {np.log(k):.4f} nats")
```

| Distribution | Entropy |
|--------------|---------|
| Deterministic ($P=1$ on one state) | 0 |
| Uniform over $k$ states | $\log k$ |
| Gaussian (differential) | $\frac{1}{2}\log(2\pi e \sigma^2)$ |

---

## Differential Entropy (Continuous Case)

For continuous variables with [PDF](../../GLOSSARY.md#pdf) $p(x)$:

$$
h(X) = -\int p(x) \log p(x)\, dx
$$
> **Readable form:** Differential entropy = integral version of Shannon entropy.

**Caution:** Differential entropy can be negative (unlike discrete entropy) because densities can exceed 1 on narrow intervals. Some discrete-case properties (like non-negativity) do not carry over exactly.

For a $d$-dimensional Gaussian $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$:

$$
h(X) = \frac{1}{2}\log\det(2\pi e \boldsymbol{\Sigma})
$$
> **Readable form:** Gaussian differential entropy grows with the volume of the covariance ellipsoid.

---

## Mutual Information

**Mutual information** measures how much knowing one variable reduces uncertainty about another:

$$
I(X; Y) = H(X) - H(X \mid Y) = \mathbb{E}_{p(x,y)}\left[\log \frac{p(x,y)}{p(x)\,p(y)}\right]
$$
> **Readable form:** Mutual information = reduction in $X$'s entropy after observing $Y$.

Properties:
- $I(X; Y) \geq 0$, with equality iff $X$ and $Y$ are independent
- Symmetric: $I(X; Y) = I(Y; X)$
- $I(X; X) = H(X)$

**Deep learning applications:**
- **InfoGAN** maximizes mutual information between latent codes and generated features
- **Information bottleneck** trades compression of input against prediction of output
- Feature selection: prefer features with high $I(X; Y)$

```python
import numpy as np
from sklearn.metrics import mutual_info_score

# Discrete MI via sklearn (histogram-based)
np.random.seed(42)
x = np.random.randint(0, 4, 1000)
y = x.copy()  # perfect dependence
y[np.random.choice(1000, 50)] = np.random.randint(0, 4, 50)  # add noise

mi = mutual_info_score(x, y)
print(f"MI(x, y) ≈ {mi:.3f} nats (scaled by log base)")
```

---

## Entropy and Coding

Shannon's source coding theorem: the expected message length under an optimal code is bounded below by entropy:

$$
\mathbb{E}[\text{message length}] \geq H(X)
$$
> **Readable form:** You cannot compress below entropy on average without losing information.

If you use a code designed for distribution $Q$ to encode samples from $P$, you pay an overhead of [KL divergence](../../GLOSSARY.md#kl-divergence) per symbol — developed in [Section 3.7](./section-07-kl-divergence-and-cross-entropy.md).

---

## Entropy in Deep Learning Practice

**Decision trees and rule learning:** prefer splits that maximally reduce label entropy (information gain).

**Softmax outputs:** a confident correct prediction has low entropy output; uniform outputs signal maximum uncertainty.

**VAE regularization:** the KL term penalizes latent codes that deviate from a prior — controlling latent entropy.

**Policy gradients (RL):** entropy bonuses encourage exploration by preventing premature collapse to deterministic policies.

```python
import torch
import torch.nn.functional as F

def entropy_of_softmax(logits):
    """Entropy of softmax distribution in nats."""
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1)

# Confident prediction: low entropy
confident = torch.tensor([[10.0, 0.0, 0.0]])
# Uncertain prediction: high entropy
uncertain = torch.tensor([[0.0, 0.0, 0.0]])

print(f"Confident entropy: {entropy_of_softmax(confident).item():.4f}")
print(f"Uncertain entropy: {entropy_of_softmax(uncertain).item():.4f}")  # ≈ log(3)
```

---

## Worked Example: Entropy of MNIST Labels

MNIST has 10 balanced digit classes. Label entropy:

$$
H(Y) = -\sum_{i=0}^{9} \frac{1}{10}\log\frac{1}{10} = \log 10 \approx 2.303 \text{ nats}
$$
> **Readable form:** Maximum uncertainty over 10 equally likely digits ≈ 2.3 nats.

A classifier achieving 99% accuracy on balanced data has output entropy near zero on correct predictions but higher on errors — monitoring per-class entropy reveals calibration issues.

---

## Entropy vs Variance

Both measure "spread," but differently:

| Measure | Domain | Sensitive to |
|---------|--------|--------------|
| Variance | Real-valued | Squared distance from mean |
| Entropy | Probability distributions | Shape of entire distribution |

A bimodal Gaussian mixture can have the same variance as a unimodal Gaussian but much higher entropy — entropy captures multimodality that variance misses.

---

## Common Mistakes

1. **Confusing self-information with entropy** — entropy is an expectation over self-information.
2. **Assuming differential entropy is always non-negative** — it can be negative for tight continuous distributions.
3. **Using bits and nats interchangeably** without conversion ($1 \text{ nat} = \log_2 e$ bits).
4. **Computing entropy from plug-in estimates with small samples** — biased for continuous MI.
5. **Treating low output entropy as always good** — overconfident wrong predictions also have low entropy.

---

## Connection to KL Divergence and Cross-Entropy

The next section develops the two quantities most directly used as training objectives:

$$
H(P, Q) = H(P) + D_{\mathrm{KL}}(P \| Q)
$$
> **Readable form:** Cross-entropy = entropy of true distribution plus KL divergence from approximation.

When $P$ is fixed (empirical labels), minimizing cross-entropy minimizes KL to the empirical distribution — the standard classification objective.

---

## Key Takeaways

1. Self-information $-\log P(x)$ quantifies surprise of a single event.
2. Entropy is expected self-information — total uncertainty in a distribution.
3. Uniform distributions maximize entropy; deterministic distributions have zero entropy.
4. Mutual information measures statistical dependence between variables.
5. Entropy provides the theoretical floor for compression and the bridge to KL/cross-entropy losses.

---

## Reflection Questions

1. Why does binary entropy peak at $p = 0.5$?
2. How does mutual information relate to independence?
3. Why can differential entropy be negative but discrete entropy cannot?
4. What does it mean if a classifier's output entropy is high on misclassified examples?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 3.13. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory*. Wiley.
- MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning Algorithms*. Cambridge.
- [GLOSSARY: Entropy](../../GLOSSARY.md#entropy)

---

**Next:** [Section 3.7 — KL Divergence and Cross-Entropy](./section-07-kl-divergence-and-cross-entropy.md)



