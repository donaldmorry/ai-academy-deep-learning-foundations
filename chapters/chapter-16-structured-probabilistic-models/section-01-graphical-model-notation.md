# Section 16.1: Graphical Model Notation

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.1  
> **Prerequisites:** [Chapter 15 - Representation Learning](../chapter-15-representation-learning/README.md); [Chapter 03 - Probability](../chapter-03-probability-information-theory/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Pictures That Factorize Probability

**Structured probabilistic models** represent joint distributions over many variables using **graphs** that encode **conditional independence**. Instead of writing a table of size $|\mathcal{X}|^n$ for $n$ variables, we factorize into local terms tied to graph structure.

Goodfellow introduces **directed** (Bayesian networks) and **undirected** (Markov random fields) graphs, **plate notation** for repeated variables, and the bridge to deep generative models in later sections.

Analogy: a family tree is a graphical model - knowing your grandparents' genes makes your cousin's DNA informative about yours only through shared ancestors (conditional independence), not through memorizing every joint combination of all relatives' genomes.

---

## Nodes, Edges, and Random Variables

Each **node** $V_i$ represents random variable $X_i$. **Edges** encode dependencies:

| Graph type | Edge $A \to B$ means | Factorization |
|------------|----------------------|---------------|
| Directed (DAG) | $A$ is parent of $B$ | $p(x) = \prod_i p(x_i \mid \mathrm{Pa}(x_i))$ |
| Undirected | $A$--$B$ neighbors in clique | $p(x) = \frac{1}{Z} \prod_C \psi_C(x_C)$ |

**Directed acyclic graph (DAG)** - no directed cycles. **Markov random field (MRF)** - undirected, potentials on cliques.

$$
p(x_1, x_2, x_3) = p(x_1) \, p(x_2 \mid x_1) \, p(x_3 \mid x_2)
$$
> **Readable form:** Joint equals product of each variable given its parents - chain graph $x_1 \to x_2 \to x_3$.

---

## Plate Notation

**Plates** denote **repeated** substructures - $N$ i.i.d. observations sharing parameters:

```
    θ
    ↓ (plate N)
   x_i
```

$$
p(\{x_i\}_{i=1}^N, \theta) = p(\theta) \prod_{i=1}^N p(x_i \mid \theta)
$$
> **Readable form:** Global parameter θ generates each observation xᵢ independently - standard i.i.d. model plate.

Plates compactly describe **exchangeable** data and hierarchical models - essential for reading ML papers and VAE notation in [Course 4, Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md).

---

## Factor Graphs

**Factor graphs** bipartite **variable nodes** and **factor nodes** - clarifies message passing algorithms (Section 16.5). Each factor connects to variables it depends on:

$$
p(x) = \frac{1}{Z} \prod_s f_s(x_{\mathcal{N}(s)})
$$
> **Readable form:** Product of local factor functions fₛ over their neighbor variables x, normalized by partition function Z.

RBMs ([Section 16.7](./section-07-deep-learning-as-graphical-models.md)) factor neatly as visible-hidden bilinear terms.

---

## Reading a Simple Model

Rain → Sprinkler → WetGrass example (classic BN):

$$
p(R, S, G) = p(R) \, p(S \mid R) \, p(G \mid S, R)
$$
> **Readable form:** Rain affects sprinkler and grass wetness; sprinkler affects grass; factorized along DAG edges.

| Variable | Parents | Meaning |
|----------|---------|---------|
| R | none | It rained |
| S | R | Sprinkler on |
| G | S, R | Grass wet |

Fewer parameters than full $2^3$ joint table if dependencies sparse.

---

## Code Example: Chain BN Sampling

```python
import numpy as np

# Binary chain: x1 -> x2 -> x3
p_x1 = np.array([0.6, 0.4])  # P(x1)
p_x2_given_x1 = np.array([[0.7, 0.3], [0.4, 0.6]])  # rows x1
p_x3_given_x2 = np.array([[0.9, 0.1], [0.2, 0.8]])

def sample_chain(n=1000):
    x1 = np.random.choice(2, size=n, p=p_x1)
    x2 = np.array([np.random.choice(2, p=p_x2_given_x1[x1[i]]) for i in range(n)])
    x3 = np.array([np.random.choice(2, p=p_x3_given_x2[x2[i]]) for i in range(n)])
    return x1, x2, x3

# Joint factorization verified by ancestral sampling (Section 16.6)
```

---

## Structured vs Tabular

For $n$ binary variables:

| Representation | Parameters (worst case) |
|----------------|-------------------------|
| Full joint table | $2^n - 1$ |
| Sparse DAG | $O(n \cdot 2^k)$, $k$ = max parent count |
| MRF with small cliques | Similar if cliques bounded |

Structure is **inductive bias** - same theme as representation learning ([Chapter 15](../chapter-15-representation-learning/README.md)).

---

## Worked Example: Gaussian Mixture Plate Diagram

Mixture of $K$ Gaussians with latent assignment $z_i \in \{1,\ldots,K\}$:

$$
p(x_i, z_i \mid \pi, \mu, \sigma) = p(z_i \mid \pi) \, \mathcal{N}(x_i \mid \mu_{z_i}, \sigma_{z_i}^2)
$$
> **Readable form:** Each point picks a component zᵢ from categorical π, then draws xᵢ from that Gaussian - plate over i = 1…N with shared (π, μ, σ).

Parameters sit **outside** the plate (shared); assignments sit **inside** (per-datapoint). Reading plate scope wrong breaks EM derivations in mixture modeling.

| Symbol | Plate scope | Role |
|--------|-------------|------|
| $\pi, \mu, \sigma$ | Outside | Global mixture params |
| $z_i$ | Inside | Latent assignment |
| $x_i$ | Inside | Observation |

---

## Comparing Parameter Counts (Binary, n=8 variables)

| Model structure | Parameters (order) |
|-----------------|-------------------|
| Full joint table | $2^8 - 1 = 255$ |
| Chain $X_1 \to \cdots \to X_8$ | $\approx 7 \times 4 = 28$ CPD entries (2 parents max 1) |
| Naive Bayes (1 root + 7 leaves) | $1 + 7 \times 2 = 15$ |

$$
\text{savings} = \frac{255 - 15}{255} \approx 94\%
$$
> **Readable form:** Sparse DAG structure can reduce parameters by orders of magnitude - why graphical models scale.

---

## Tradeoff Summary

| Goal | Use directed BN | Use undirected MRF |
|------|-----------------|---------------------|
| Causal generative story | Yes | Harder |
| Symmetric coupling | Moralize | Native |
| Fast exact sampling tree | Ancestral | Special cases |
| Cycles in dependencies | Forbidden | Allowed |

---

## Connection to Course 4

Graphical models underpin generative deep learning:

- **VAE plate diagrams** - latents zᵢ, data xᵢ, global θ ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md))
- **GAN implicit models** - no explicit joint factorization but generator defines pushforward ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md))
- **EBM factorization** - energy sums local terms ([Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md))
- **Diffusion** - Markov chain over timesteps ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md))

Multimodal models ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) use graphical structure for image-text dependencies.

---

## Common Pitfalls

1. **Confusing directed and undirected semantics** - arrow vs undirected edge imply different factorizations.
2. **Cycles in Bayesian networks** - not allowed; use undirected or factor graphs instead.
3. **Ignoring hidden variables** - marginal likelihood requires summing unobserved nodes.
4. **Plate scope errors** - misdrawing which variables repeat breaks factorization.
5. **Assuming all nodes observed** - inference needed for missing data (Section 16.5).

---

## Key Takeaways

1. Graphical models factorize joint distributions via nodes (variables) and edges (dependencies).
2. Bayesian networks use directed DAG factorization; MRFs use undirected clique potentials.
3. Plate notation compactly represents i.i.d. and hierarchical repetition.
4. Factor graphs unify message passing views of inference.
5. Structure reduces parameters and guides algorithms - foundation for deep generative models.

---

## Reflection Questions

1. Factorize a 3-node fully connected DAG $A \to B, A \to C, B \to C$.
2. How many parameters in a binary joint vs chain of 10 variables?
3. Draw the plate diagram for a Gaussian mixture model.
4. When is an undirected model preferred over directed?
5. Where does the VAE latent variable appear in plate notation?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Koller, D., & Friedman, N. (2009). *Probabilistic Graphical Models*.
- Course 4 - [Variational Autoencoders](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)

---

**Previous:** [Section 15.8 - Evaluating Representations](../chapter-15-representation-learning/section-08-evaluating-representations.md)  
**Next:** [Section 16.2 - Bayesian Networks](./section-02-bayesian-networks.md)
