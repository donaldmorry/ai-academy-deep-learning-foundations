# Section 16.2: Bayesian Networks

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.2  
> **Prerequisites:** [Section 16.1](./section-01-graphical-model-notation.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Directed Stories About Cause and Effect

A **Bayesian network** (Belief network) is a **directed acyclic graph (DAG)** where each node $X_i$ has conditional distribution given **parents** $\mathrm{Pa}(X_i)$:

$$
p(x) = \prod_{i=1}^{n} p(x_i \mid \mathrm{Pa}(x_i))
$$
> **Readable form:** Joint probability equals product of local conditional tables - one factor per node given its parents.

Edges suggest **causal** or **generative** direction (interpret carefully - causation requires extra assumptions), but mathematically define factorization and conditional independence ([Section 16.4](./section-04-conditional-independence.md)).

Analogy: a recipe DAG - flour and eggs combine into batter, batter and heat into cake. You factorize the "kitchen outcome" by steps, not by listing every simultaneous combination of raw ingredients and oven states.

---

## Local Conditional Probability Tables

Each node stores $p(x_i \mid \mathrm{Pa}(x_i))$ - size $|\mathcal{X}_i| \times \prod_{j \in \mathrm{Pa}(i)} |\mathcal{X}_j|$.

| Structure | Parent set | Param savings vs full joint |
|-----------|------------|----------------------------|
| Naive Bayes | Class Y only | $O(C \cdot n)$ features |
| Hidden Markov Model | Previous state | $O(T \cdot S^2)$ vs $S^T$ |
| Fully connected DAG | All predecessors | Minimal savings |

**Naive Bayes** classifier:

$$
p(y \mid x) \propto p(y) \prod_j p(x_j \mid y)
$$
> **Readable form:** Class prior times product of feature likelihoods given class - features conditionally independent given label.

Despite unrealistic independence, naive Bayes works for spam filtering and baselines.

---

## Causal vs Statistical Interpretation

Pearl's **causal** interpretation: interventions $do(X=x)$ cut incoming edges and fix $X$:

$$
p(y \mid do(x)) \neq p(y \mid x) \quad \text{when confounders exist}
$$
> **Readable form:** Observing X differs from forcing X - graphical models distinguish seeing vs doing with do-calculus (beyond this section's scope).

Goodfellow emphasizes **generative** use: sample ancestors first, then descendants - **ancestral sampling** (Section 16.6).

---

## Example: Medical Diagnosis Network

```
    Flu ──→ Fever
      ↘       ↗
       → Fatigue
```

$$
p(F, R, T) = p(F) \, p(R \mid F) \, p(T \mid F, R)
$$
> **Readable form:** Flu causes fever and fatigue; fever and flu jointly influence test result T.

Inference: compute $p(F \mid T=t_{\text{obs}})$ - requires summing hidden configurations (Section 16.5).

---

## Code Example: Naive Bayes as BN

```python
import numpy as np

class GaussianNaiveBayes:
    """Continuous features, class-conditional Gaussians."""
    def __init__(self):
        self.classes_ = None
        self.mean_ = {}
        self.var_ = {}
        self.prior_ = {}

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        for c in self.classes_:
            Xc = X[y == c]
            self.mean_[c] = Xc.mean(axis=0)
            self.var_[c] = Xc.var(axis=0) + 1e-9
            self.prior_[c] = (y == c).mean()

    def predict_log_proba(self, X):
        log_p = []
        for c in self.classes_:
            lp = np.log(self.prior_[c])
            lp += -0.5 * (((X - self.mean_[c]) ** 2) / self.var_[c] + np.log(2 * np.pi * self.var_[c])).sum(axis=1)
            log_p.append(lp)
        return np.stack(log_p, axis=1)

# Factorization: p(c) prod_j p(x_j | c)
```

---

## Worked Example: Sprinkler BN Parameter Count

Variables: R, S, G binary (Section 16.1 rain example).

| CPD | Table size |
|-----|------------|
| $p(R)$ | 1 free param |
| $p(S \mid R)$ | 2 rows × 1 free each = 2 |
| $p(G \mid S, R)$ | 4 rows × 1 free each = 4 |
| **Total** | **7** vs **7** free for full joint $2^3-1=7$ |

This tiny model is **fully connected** in dependencies - savings appear as parent count grows sublinearly vs $2^n$.

For **naive Bayes** with $n=100$ binary features, 10 classes:

$$
|\theta| = (C-1) + n \cdot C \cdot 1 \approx 10 + 1000 = 1010 \ll 2^{100}
$$
> **Readable form:** Thousands of parameters vs astronomically many joint entries - structure matters at scale.

---

## Autoregressive Neural BN for Images

PixelCNN factorization order $\pi$ over pixels:

$$
\log p(x) = \sum_{i=1}^{D} \log p(x_{\pi(i)} \mid x_{\pi(<i)})
$$
> **Readable form:** Log probability sums log conditionals in fixed order - tractable likelihood, sequential sampling.

Each conditional is a **neural CPD** - CNN sees only previously generated pixels (masked convolutions). Connects to Course 4 autoregressive flows and diffusion as alternative factorizations.

---

## Tradeoff Summary

| Model | Tractable likelihood? | Fast sample? | Cycles OK? |
|-------|----------------------|--------------|------------|
| BN (general) | Often no | Ancestral if DAG | No |
| Autoregressive BN | Yes | Sequential | No |
| Naive Bayes | Yes | Trivial | No |
| MRF | No (need Z) | MCMC | Yes |

---

## Deep Directed Models

**Sigmoid belief networks**, **deep autoregressive models** (PixelCNN), and **VAEs** extend BNs with neural conditionals:

$$
p(x_i \mid \mathrm{Pa}(x_i)) = \mathcal{N}(\mu_\theta(\mathrm{Pa}(x_i)), \sigma_\theta^2)
$$
> **Readable form:** Neural net outputs Gaussian parameters given parents - parameters shared across factorizations.

Autoregressive factorization for images:

$$
p(x) = \prod_i p(x_i \mid x_{<i})
$$
> **Readable form:** Order pixels; each pixel conditioned on previous - tractable likelihood, sequential sampling.

---

## Connection to Course 4

Directed deep generative models in Course 4:

- **VAEs** ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - $p(z)$, $p(x \mid z)$ as BN with latent z
- **GANs** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - implicit generator defines directed sampling $z \to x$ without explicit $p(x)$
- **Diffusion** ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - reverse Markov chain as directed temporal BN

Multimodal directed models ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) condition text on image or joint latents.

---

## Common Pitfalls

1. **Cycles in graph** - invalid BN; use factor graph or undirected model.
2. **Confusing $p(x \mid y)$ with $p(y \mid x)$** - Bayes rule reverses arrows in inference.
3. **Overfitting CPTs** - small data + large parent sets → sparse table noise; use parametric (neural) CPDs.
4. **Causal claims from DAG alone** - need intervention data or assumptions.
5. **Missing normalization** - product of conditionals always integrates to 1 for valid DAG.

---

## Key Takeaways

1. Bayesian networks factorize joints as products of local conditionals along a DAG.
2. Parent sets encode direct dependencies; structure reduces parameters.
3. Naive Bayes and HMMs are classic BN examples with tractable inference special cases.
4. Neural conditionals scale BNs to high-dimensional data (VAE, autoregressive models).
5. Ancestral sampling generates data by propagating from root nodes downward.

---

## Reflection Questions

1. Write the factorization for HMM with states $s_t$ and observations $o_t$.
2. How many parameters in naive Bayes with n binary features and C classes?
3. Why must Bayesian networks be acyclic?
4. Compare autoregressive $p(x)$ to VAE latent model.
5. What is $p(y \mid x)$ in terms of BN factors for naive Bayes?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems*.
- Course 4 - [Variational Autoencoders](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)

---

**Previous:** [Section 16.1 - Graphical Model Notation](./section-01-graphical-model-notation.md)  
**Next:** [Section 16.3 - Undirected Models](./section-03-undirected-models.md)
