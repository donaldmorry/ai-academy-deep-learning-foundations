# Section 3.8: Structured Probabilistic Models

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3.14  
> **Prerequisites:** [Section 3.4](./section-04-bayes-rule.md); [Section 3.2](./section-02-random-variables.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

When many random variables interact, writing the full **joint distribution** $P(x_1, \ldots, x_n)$ explicitly is intractable — it requires specifying exponentially many parameters. **Structured probabilistic models** (also called **graphical models**) encode independence assumptions as graphs, factorizing the joint into a product of local terms.

Goodfellow's preview in Chapter 3.14 is the foundation for [Chapter 16](../chapter-16-structured-probabilistic-models/README.md) and explains why deep learning's layer-wise factorization is itself a structured model — just one where dependencies are learned rather than hand-specified.

---

## The Chain Rule Factorization

Any joint distribution can always be written using the chain rule ([Section 3.2](./section-02-random-variables.md)):

$$
P(x_1, \ldots, x_n) = P(x_1) \prod_{i=2}^{n} P(x_i \mid x_1, \ldots, x_{i-1})
$$
> **Readable form:** Joint = first variable alone × each subsequent variable given all predecessors.

Without assumptions, each conditional can depend on all previous variables — no savings. **Structure** means most conditionals depend only on a small subset (parents).

---

## Conditional Independence Simplifies Factorization

If $x_3$ is **conditionally independent** of $x_1$ given $x_2$ (written $x_3 \perp x_1 \mid x_2$):

$$
P(x_1, x_2, x_3) = P(x_1)\, P(x_2 \mid x_1)\, P(x_3 \mid x_2)
$$
> **Readable form:** $x_3$ only needs to know $x_2$, not $x_1$ — one factor drops a dependency.

Repeated application yields compact factorizations. The graph encodes which variables are parents of which.

---

## Bayesian Networks (Directed Models)

A **[Bayesian network](../../GLOSSARY.md#bayesian-network)** is a directed acyclic graph (DAG) where nodes are random variables and edges encode direct dependencies. The joint factorizes as:

$$
P(\mathbf{x}) = \prod_{i=1}^{n} P(x_i \mid \mathrm{Pa}(x_i))
$$
> **Readable form:** Joint = product of each variable given its parents in the graph.

**Example: Naive Bayes classifier**

$$
P(y, x_1, \ldots, x_d) = P(y) \prod_{j=1}^{d} P(x_j \mid y)
$$
> **Readable form:** Class prior × product of per-feature likelihoods given class.

Graph structure: $y$ is parent of every feature; features are conditionally independent given $y$.

```python
import numpy as np

class NaiveBayesBernoulli:
    """Structured model: P(y) * prod_j P(x_j | y)."""
    def __init__(self, n_features):
        self.n_features = n_features
        self.p_y = np.array([0.5, 0.5])  # P(y=0), P(y=1)
        # P(x_j=1 | y) for each feature j and class y
        self.p_x_given_y = np.full((n_features, 2), 0.5)

    def fit(self, X, y):
        """X: (m, d) binary, y: (m,) binary."""
        for c in [0, 1]:
            mask = y == c
            self.p_y[c] = mask.mean()
            self.p_x_given_y[:, c] = X[mask].mean(axis=0)

    def predict_log_proba(self, x):
        """Log P(y | x) ∝ log P(y) + sum_j log P(x_j | y)."""
        log_joint = np.zeros(2)
        for c in [0, 1]:
            log_joint[c] = np.log(self.p_y[c] + 1e-10)
            for j in range(self.n_features):
                p = self.p_x_given_y[j, c] if x[j] else 1 - self.p_x_given_y[j, c]
                log_joint[c] += np.log(p + 1e-10)
        # Normalize to posterior (subtract log P(x))
        log_joint -= np.logaddexp.reduce(log_joint)
        return log_joint
```

---

## Markov Random Fields (Undirected Models)

An **[MRF](../../GLOSSARY.md#markov-random-field)** uses an undirected graph. The joint is a product of **factors** over cliques (fully connected subgraphs), normalized by a partition function $Z$:

$$
P(\mathbf{x}) = \frac{1}{Z} \prod_{c \in \mathcal{C}} \psi_c(\mathbf{x}_c)
$$
> **Readable form:** Probability = product of local compatibility scores / normalizer.

$Z = \sum_{\mathbf{x}} \prod_c \psi_c(\mathbf{x}_c)$ is often intractable — a central challenge in [Chapter 18](../chapter-18-partition-function/README.md).

**Energy-based view:** define energy $E(\mathbf{x}) = -\sum_c \log \psi_c(\mathbf{x}_c)$, then $P(\mathbf{x}) \propto \exp(-E(\mathbf{x}))$. [Boltzmann machines](../chapter-20-deep-generative-models/README.md) use this form.

---

## Example: Markov Chain

A **first-order Markov chain** assumes each variable depends only on its immediate predecessor:

$$
P(x_1, \ldots, x_T) = P(x_1) \prod_{t=2}^{T} P(x_t \mid x_{t-1})
$$
> **Readable form:** Joint = initial state × transitions along the chain.

This structure powers hidden Markov models (HMMs), language n-grams, and autoregressive sequence models. A transformer autoregressively factorizes:

$$
P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \ldots, x_{t-1})
$$
> **Readable form:** The joint probability is built by multiplying the conditional factors specified by the model.

with dependencies mediated by attention rather than a fixed sparse graph.

---

## Deep Feedforward Networks as Structured Models

A feedforward network defines:

$$
P(y \mid \mathbf{x}) = \text{softmax}(\mathbf{W}^{(L)} \mathbf{h}^{(L-1)} + \mathbf{b}^{(L)})
$$
> **Readable form:** Softmax turns raw scores into a normalized distribution, so larger logits receive more probability mass.

where hidden layers $\mathbf{h}^{(l)} = f^{(l)}(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)})$ compose deterministic transformations. The **graph** is a layered DAG: each layer's units depend only on the previous layer.

Unlike hand-crafted Bayesian networks, the structure is fixed (fully connected or convolutional) but **parameters are learned** — trading interpretable sparse graphs for flexible dense computation ([Chapter 06](../chapter-06-deep-feedforward-networks/README.md)).

---

## Inference in Structured Models

**Inference** means computing $P(\mathbf{x}_\mathcal{Q} \mid \mathbf{x}_\mathcal{E})$ for query variables $\mathcal{Q}$ given evidence $\mathcal{E}$. For general graphs, exact inference is #P-hard; practitioners use:

| Method | Idea | When used |
|--------|------|-----------|
| Variable elimination | Sum out variables systematically | Small treewidth graphs |
| Belief propagation | Message passing on trees | Polytrees |
| MCMC | Sample from posterior | Intractable Z ([Chapter 17](../chapter-17-monte-carlo-methods/README.md)) |
| Variational inference | Optimize tractable $q$ approximating $p$ | VAEs, LDA ([Chapter 19](../chapter-19-approximate-inference/README.md)) |

Deep learning sidesteps explicit inference for discriminative tasks by directly parameterizing $P(y \mid \mathbf{x})$.

---

## Worked Example: Explaining Away

Three variables: fire alarm $A$, fire $F$, earthquake $E$. $F \to A$ and $E \to A$. Initially $P(F) = 0.01$. You hear the alarm ($A=1$), so $P(F)$ rises. Then you learn there was an earthquake ($E=1$). Now $P(F \mid A, E)$ may **decrease** — the earthquake explains the alarm, reducing the need to invoke fire.

> **Readable form:** Explaining away = observing one cause makes another cause less likely when both can produce the same effect.

This conditional dependence structure $F \not\perp E \mid A$ is impossible in naive Bayes but natural in Bayesian networks.

---

## Comparison: Directed vs Undirected

| Aspect | Bayesian network | MRF |
|--------|-----------------|-----|
| Graph | Directed acyclic | Undirected |
| Factorization | $\prod_i P(x_i \mid \mathrm{Pa}_i)$ | $\frac{1}{Z}\prod_c \psi_c$ |
| Normalization | Automatic (conditionals sum to 1) | Requires computing $Z$ |
| Locality | Causal / generative | Compatibility / energy |
| Example | HMM, naive Bayes | Ising model, CRF |

**Conditional Random Fields (CRFs)** are undirected models for $P(y \mid \mathbf{x})$ — used in structured prediction before deep learning dominated NLP.

---

## Common Mistakes

1. **Confusing marginal independence with conditional independence** — $x \perp y$ does not imply $x \perp y \mid z$.
2. **Using a DAG with cycles** — not a valid Bayesian network without temporal unfolding.
3. **Ignoring partition function intractability** — MRF training requires approximations or restricted architectures.
4. **Assuming naive Bayes is "Bayesian"** — it is a structured generative model with strong independence assumptions.
5. **Treating neural network layers as conditionally independent** — all paths connect through the computation graph.

---

## Connection to Later Chapters

- [Chapter 16](../chapter-16-structured-probabilistic-models/README.md) — full treatment of graphical models
- [Chapter 17](../chapter-17-monte-carlo-methods/README.md) — sampling for inference
- [Chapter 19](../chapter-19-approximate-inference/README.md) — variational methods
- [Course 2, Chapter 13](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md) — AIMA Bayesian networks

---

## Key Takeaways

1. Structured models factorize joints using conditional independence — exponential savings.
2. Bayesian networks use directed factorization $P(x_i \mid \mathrm{Pa}(x_i))$.
3. MRFs use undirected factors with an often-intractable partition function.
4. Markov chains and autoregressive models are chain-structured factorizations.
5. Deep networks are structured models with learned parameters on a fixed architecture graph.

---

## Reflection Questions

1. How many parameters does a full joint over $n$ binary variables need vs a naive Bayes model?
2. What is "explaining away" and why cannot naive Bayes represent it?
3. Why is the partition function $Z$ difficult for MRFs but not for Bayesian networks?
4. How does an autoregressive language model factorize the joint over tokens?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 3.14. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Koller, D., & Friedman, N. (2009). *Probabilistic Graphical Models*. MIT Press.
- [GLOSSARY: Bayesian Network](../../GLOSSARY.md#bayesian-network)

---

**Next:** [Section 3.9 — Maximum Likelihood](./section-09-maximum-likelihood.md)
