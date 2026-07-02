# Section 16.4: Conditional Independence

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.4  
> **Prerequisites:** [Section 16.3](./section-03-undirected-models.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## When Variables Tell You Nothing About Each Other

**Conditional independence** is the semantic content of graphical models. Variables $A$ and $B$ are **conditionally independent given** $C$ if:

$$
A \perp B \mid C \quad \Leftrightarrow \quad p(A, B \mid C) = p(A \mid C) \, p(B \mid C)
$$
> **Readable form:** Once you know C, learning B does not change your belief about A - C screens off A from B.

Graphical models encode these relations in **graph separation** - d-separation (directed) and **Markov separation** (undirected) - enabling tractable inference by skipping irrelevant variables.

Analogy: knowing the weather forecast (C) makes umbrella choice (A) and picnic plan (B) independent - you don't need to know picnic plans to guess umbrella use if you already heard "thunderstorms."

---

## d-Separation in Bayesian Networks

Three **v-structures** and flow rules on a DAG:

1. **Chain** $A \to C \to B$: $A \perp B \mid C$
2. **Fork** $A \leftarrow C \to B$: $A \perp B \mid C$
3. **Collider** $A \to C \leftarrow B$: $A \perp B$ marginally; **not** independent given $C$ or descendants of $C$

**d-separation**: set $S$ **d-separates** $A$ from $B$ if every path from $A$ to $B$ is blocked by $S$ (blocked = pass through chain/fork node in $S$, or collider not in $S$ and no descendant of collider in $S$).

If $S$ d-separates $A$ and $B$, then $A \perp B \mid S$ in all distributions **Markov** to the graph.

---

## Markov Blanket

Minimal set making node $X_i$ independent of all others:

**Directed BN**: parents + children + children's other parents

**Undirected MRF**: neighbors of $X_i$

$$
p(x_i \mid x_{\setminus i}) = p(x_i \mid \mathrm{MB}(x_i))
$$
> **Readable form:** Full conditional of $x_i$ given entire rest depends only on Markov blanket - local Gibbs updates use only MB.

Gibbs sampling ([Section 16.6](./section-06-sampling-methods-preview.md)) updates one variable at a time conditioning on its blanket.

---

## I-Maps, D-Maps, Perfect Maps

| Term | Meaning |
|------|---------|
| I-map | All CI in graph hold in distribution |
| D-map | All CI in distribution hold in graph |
| Perfect map | Exact match of CI statements |

Not every CI set has a perfect DAG map - **faithfulness** assumption says distribution doesn't hide extra independences.

---

## Example: Explaining Away

Collider structure: Sprinkler $S$ and Rain $R$ → WetGrass $G$.

- $S \perp R$ marginally
- Given $G=1$, $S$ and $R$ become **dependent** (explaining away)

$$
p(S, R \mid G) \neq p(S \mid G) \, p(R \mid G)
$$
> **Readable form:** Seeing wet grass couples sprinkler and rain - if grass is wet and no rain, sprinkler more likely.

Critical for inference algorithms - conditioning on colliders opens paths.

---

## Code Example: Verifying CI on Samples

```python
import numpy as np
from scipy.stats import chi2_contingency

def sample_collider(n=50000):
    s = np.random.binomial(1, 0.3, n)
    r = np.random.binomial(1, 0.2, n)
    g = (s | r).astype(int)  # OR: wet if sprinkler OR rain
    return s, r, g

s, r, g = sample_collider()
# Marginal: S independent of R
tbl = np.histogram2d(s, r, bins=2)[0]
chi2, p, _, _ = chi2_contingency(tbl + 1e-8)
# Conditional on G=1: dependence increases (explaining away)
mask = g == 1
tbl_g = np.histogram2d(s[mask], r[mask], bins=2)[0]
```

Use for intuition; formal CI requires d-separation proofs.

---

## Worked Example: d-Separation on a V-Structure

Graph: $A \to C \leftarrow B$, observe nothing vs observe $C$.

| Query | d-separated? | $A \perp B$? |
|-------|--------------|--------------|
| Given {} | Yes (collider blocked) | Yes marginally |
| Given $\{C\}$ | No (collider opened) | No |
| Given $\{C, D\}$, $D$ child of $C$ | No | No |

$$
p(A, B \mid C) = \frac{p(A) p(B) p(C \mid A, B)}{p(C)} \neq p(A \mid C) p(B \mid C)
$$
> **Readable form:** Conditioning on collider C creates dependence between causes A and B - "explaining away."

---

## Faithfulness and Edge Minimality

**Faithfulness:** no conditional independences beyond those implied by graph - distribution "uses" all edges.

**Minimality:** removing any edge adds CI not in distribution - graph has no redundant edges.

Violations occur with **parameter cancellations** (e.g., XOR-like deterministic relationships) - rare in practice but break structure learning algorithms.

---

## Tradeoff Summary

| Task | Tool |
|------|------|
| Read CI from DAG | d-separation |
| Read CI from MRF | Separation in undirected graph |
| Local Gibbs update | Markov blanket |
| Causal effect | do-calculus (directed) |

The **Markov blanket** is the minimal conditioning set for Gibbs updates: only blanket variables enter $p(x_i \mid x_{\setminus i})$ in both directed and undirected models.

---

## Conditional Independence and Deep Learning

Neural networks **do not** expose CI structure explicitly, but design choices encode it:

- **Dropout** - approximate Bayesian model averaging
- **Weight tying** in CNNs - exchangeable local independence assumptions
- **VAE factorization** - $z \perp x' \mid z$ for i.i.d. latents given z

Structured models make CI **explicit** for interpretability and efficient inference.

---

## Connection to Course 4

Conditional independence structures generative architectures:

- **VAE** ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - $x_i \perp x_j \mid z$ for i.i.d. decoder given z
- **GAN generator** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - components of $x$ correlated through shared z (not independent)
- **Diffusion** ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - Markov property $x_t \perp x_{<t-1} \mid x_{t-1}$
- **Multimodal** ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - image and text independent given shared embedding

EBMs ([Chapter 07 - EBMs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) encode soft dependencies without directed CI factorization.

---

## Common Pitfalls

1. **Collider conditioning without recognizing it** - spurious correlations in observational data.
2. **Assuming marginal independence from graph distance** - only separation rules count.
3. **Confusing d-separation with correlation zero** - linear correlation can vanish while dependence remains.
4. **Wrong I-map** - missing edges imply false CI if distribution not faithful.
5. **Blocking all paths incorrectly** - descendants of colliders matter.

---

## d-Separation Quick Reference

| Pattern | $A \perp B \mid C$? |
|---------|---------------------|
| Chain $A\to M\to B$, given $M$ | Yes |
| Fork $A\leftarrow M\to B$, given $M$ | Yes |
| Collider $A\to M\leftarrow B$, given $M$ | No (opens path) |
| Collider, given {} | Yes (blocked) |

Memorize collider **explaining away** - the most common inference bug in applied BN work.

---

## Key Takeaways

1. Conditional independence $A \perp B \mid C$ means C screens A from B.
2. d-separation reads CI from DAGs via chain, fork, and collider rules.
3. Markov blanket is the minimal conditioning set for local Gibbs updates.
4. Explaining away (colliders) creates dependence when conditioning on effects.
5. Explicit CI structure enables tractable inference and interpretable models.

---

## Reflection Questions

1. d-separate A and B given {} in chain A→C→B?
2. Find Markov blanket of node H in RBM (visible-hidden bipartite).
3. Give a real-world explaining-away example beyond sprinkler.
4. When does a distribution lack a perfect BN map?
5. How does VAE decoder factorization encode CI?
6. Give an explaining-away example outside the sprinkler network.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems* - d-separation.
- Course 4 - [Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)

---

**Previous:** [Section 16.3 - Undirected Models](./section-03-undirected-models.md)  
**Next:** [Section 16.5 - Inference Overview](./section-05-inference-overview.md)
