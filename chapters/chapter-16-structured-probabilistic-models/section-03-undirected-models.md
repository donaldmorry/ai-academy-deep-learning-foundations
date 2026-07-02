# Section 16.3: Undirected Models

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.3  
> **Prerequisites:** [Section 16.2](./section-02-bayesian-networks.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Symmetric Preferences Without Arrows

**Undirected graphical models** ( **Markov random fields**, **Markov networks**) use undirected edges to encode **soft constraints** between variables. Unlike Bayesian networks, there is no parent-child factorization - instead, **clique potentials** multiply:

$$
p(x) = \frac{1}{Z(\theta)} \prod_{C \in \mathcal{C}} \psi_C(x_C)
$$
> **Readable form:** Probability proportional to product of nonnegative potential functions ψ on each clique C, divided by partition function Z ensuring normalization.

$Z(\theta) = \sum_x \prod_C \psi_C(x_C)$ - often **intractable** for large models - central challenge for inference and training.

Analogy: a group photo where everyone pairwise adjusts posture until the whole scene looks natural - no single "director" (directed root), only mutual compatibility (undirected potentials).

---

## Cliques and Potentials

A **clique** is a fully connected subset of nodes. **Pairwise MRF** uses edges as 2-node cliques:

$$
p(x) = \frac{1}{Z} \exp\left( \sum_{(i,j) \in E} E_{ij}(x_i, x_j) + \sum_i b_i(x_i) \right)
$$
> **Readable form:** Energy E sums edge interactions and node biases; higher ψ = lower energy = more probable.

**Energy-based formulation**:

$$
p(x) = \frac{\exp(-E(x))}{Z}, \quad E(x) = -\sum_C \log \psi_C(x_C)
$$
> **Readable form:** Log-potential sums define energy; Boltzmann distribution prefers low energy states.

See [Course 4, Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md) for deep EBM training.

---

## Directed vs Undirected

| Aspect | Bayesian network | MRF |
|--------|------------------|-----|
| Edges | Directed | Undirected |
| Factorization | Local conditionals | Clique potentials |
| Normalization | Automatic per CPD | Global Z often hard |
| Cycles | Forbidden | Allowed |
| Example | Naive Bayes | Ising model, RBM |

Some distributions factor both ways; **moralization** converts BN to MRF by marrying parents.

---

## Ising and Boltzmann Machines

Binary variables $s_i \in \{-1, +1\}$:

$$
E(s) = -\sum_{(i,j) \in E} W_{ij} s_i s_j - \sum_i b_i s_i
$$
> **Readable form:** Energy favors aligned neighbor spins (ferromagnetic) when $W_{ij} > 0$ - classic statistical physics.

**Restricted Boltzmann Machine (RBM)** - bipartite visible $v$ and hidden $h$, no within-layer edges:

$$
E(v, h) = -v^\top W h - b^\top v - c^\top h
$$
> **Readable form:** Biliner energy couples visible to hidden only - enables efficient Gibbs sampling (Section 16.6, 16.7).

---

## Conditional Independence in MRFs

Variables are **conditionally independent** given **separators** in graph - if removing a set S separates A from B, then $A \perp B \mid S$ ([Section 16.4](./section-04-conditional-independence.md)).

**Markov blanket** for node $i$: neighbors plus neighbors' other neighbors - minimal conditioning set for independence from rest of graph.

---

## Code Example: Ising Gibbs Step

```python
import numpy as np

def gibbs_ising(s, W, b, beta=1.0):
    """One full sweep Gibbs update for binary spins s in {-1,+1}."""
    n = len(s)
    for i in range(n):
        h_field = b[i] + (W[i, :] @ s) - W[i, i] * s[i]  # exclude self
        p_plus = 1 / (1 + np.exp(-2 * beta * h_field))
        s[i] = 1 if np.random.rand() < p_plus else -1
    return s

# Boltzmann: P(s) propto exp(-beta * E(s)); Z unknown but Gibbs samples from p
```

RBM uses same logic on visible/hidden blocks ([Section 16.7](./section-07-deep-learning-as-graphical-models.md)).

---

## Temperature and Boltzmann Distribution

**Temperature** $T$ scales energy:

$$
p(x) = \frac{\exp(-E(x)/T)}{Z(T)}
$$
> **Readable form:** High T flattens distribution (more random); low T concentrates on minima - simulated annealing uses gradual cooling.

As $T \to 0$, sampling approaches **MAP** on energy landscape - link to inference and optimization.

---

## Worked Example: 4-Node Ising on a Cycle

Nodes on a square with 4 edges - undirected cycle (not valid as BN without extra variables):

$$
E(s) = -J(s_1 s_2 + s_2 s_3 + s_3 s_4 + s_4 s_1) - b\sum_i s_i
$$
> **Readable form:** Ferromagnetic coupling J favors aligned neighbors on ring; field b biases toward +1 spin.

Gibbs updates use only local neighbors - $O(1)$ per spin despite global partition function. Contrast with computing Z by summing $2^4=16$ states (tractable here, not for large grids).

| Quantity | Exact (16 states) | Gibbs estimate |
|----------|-------------------|----------------|
| $\mathbb{E}[s_1]$ | Sum over table | Average after burn-in |
| Z | Sum of exp(-βE) | Not needed for Gibbs |

---

## Tradeoff Summary

| Goal | Directed BN | Undirected MRF |
|------|-------------|----------------|
| Causal intervention | do-calculus | Not native |
| Symmetric penalty | Awkward | Natural |
| Partition Z | Usually tractable per CPD | Often hard |
| RBMs / deep energy | - | Native |

Undirected edges encode **compatibility** not causation - reserve directed BNs for intervention queries with $do(\cdot)$ ([Section 16.2](./section-02-bayesian-networks.md)).

---

## Partition Function Challenge

Computing $Z$ sums exponentially many states - **intractable** for large MRFs. Training strategies:

- **Contrastive divergence** - approximate gradient via short Gibbs chains
- **Score matching / noise contrastive estimation** - avoid Z
- **Variational bounds** - approximate $\log Z$

Deep EBMs and RBMs inherit this ([Course 4, Chapter 07 - EBMs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)).

---

## Connection to Course 4

Undirected models dominate certain generative paradigms:

- **RBMs and deep Boltzmann machines** - foundation for early deep learning ([Section 16.7](./section-07-deep-learning-as-graphical-models.md))
- **EBMs** ([Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) - define $p(x) \propto \exp(-E_\theta(x))$
- **GANs** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - avoid Z via adversarial training of implicit sampler
- **Diffusion** ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - sequence of conditioned Gaussians (directed) but score learning connects to energy gradients

Multimodal contrastive models ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) use symmetric similarity - undirected spirit.

---

## Common Pitfalls

1. **Trying to read causality from undirected edges** - potentials encode correlation, not cause.
2. **Ignoring Z in training** - likelihood gradient needs contrastive term.
3. **Non-positive potentials** - use log-domain energies for stability.
4. **Confusing MRF with factor graph** - factor graph can represent same model with clearer inference.
5. **Gibbs without burn-in** - samples biased (Section 16.6).

---

## Key Takeaways

1. MRFs factorize as normalized products of clique potentials.
2. Energy $E(x)$ defines Boltzmann distribution; low energy = high probability.
3. RBMs are bipartite undirected models central to deep learning history.
4. Partition function Z is the main computational bottleneck.
5. Undirected models suit symmetric coupling; directed models suit generative stories.

---

## Reflection Questions

1. Write energy for RBM and identify cliques.
2. Why is Z unnecessary for Gibbs sampling?
3. Convert simple BN (A→B) to moralized MRF.
4. What does contrastive divergence approximate?
5. How do GANs sidestep explicit Z?

## Undirected-Model Review Check

For a three-variable MRF, write one potential for each edge and one energy for the full assignment. Then explain whether each edge is a causal claim or only a compatibility relation.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Hinton, G. E. (2012). A practical guide to training restricted Boltzmann machines.
- Course 4 - [Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)

---

**Previous:** [Section 16.2 - Bayesian Networks](./section-02-bayesian-networks.md)  
**Next:** [Section 16.4 - Conditional Independence](./section-04-conditional-independence.md)


