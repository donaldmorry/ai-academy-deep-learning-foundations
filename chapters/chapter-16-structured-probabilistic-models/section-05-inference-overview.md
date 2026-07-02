# Section 16.5: Inference Overview

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.5  
> **Prerequisites:** [Section 16.4](./section-04-conditional-independence.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Questions We Ask of Probabilistic Models

**Inference** computes quantities from a joint model $p(x, h)$ given **evidence** on observed variables:

| Query type | Formula | Example |
|------------|---------|---------|
| Marginal | $p(x_{\mathcal{O}}) = \sum_{x_{\mathcal{H}}} p(x_{\mathcal{O}}, x_{\mathcal{H}})$ | Likelihood of observations |
| Conditional | $p(x_{\mathcal{H}} \mid x_{\mathcal{O}})$ | Infer latents given data |
| MAP | $\arg\max_{x_{\mathcal{H}}} p(x_{\mathcal{H}} \mid x_{\mathcal{O}})$ | Most likely hidden state |

$\mathcal{O}$ = observed, $\mathcal{H}$ = hidden. Deep learning often hides inference inside forward passes (VAE encoder) or approximates it (amortized inference).

Analogy: inference is detective work - the graphical model is the case file; evidence is clues; marginals and posteriors are updated suspect profiles.

---

## Exact Inference

**Variable elimination** (sum-product algorithm): multiply factors, sum out hidden variables one at a time - complexity depends on **induced width** (treewidth).

**Belief propagation** (message passing): exact on **trees** and **polytrees**; iterative on loopy graphs (approximate).

For chain HMM:

$$
p(s_t \mid o_{1:T}) \propto \underbrace{p(s_t \mid o_{\leq t})}_{\text{forward}} \underbrace{p(o_{>t} \mid s_t)}_{\text{backward}}
$$
> **Readable form:** Forward-backward combines past and future evidence for state $s_t$ - dynamic programming exploit structure.

| Graph class | Exact inference |
|-------------|-----------------|
| Tree, polytree | Linear time message passing |
| Low treewidth | Variable elimination tractable |
| General BN | #P-hard in worst case |

---

## Intractability and Why Deep Models Approximate

Summing or integrating hidden variables scales exponentially in general:

$$
p(x) = \sum_h p(x, h) \quad \text{or} \quad p(x) = \int p(x, z) \, dz
$$
> **Readable form:** Marginal likelihood requires summing all hidden configurations - intractable for large h or continuous z.

**VAE amortized inference** ([Course 4, Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)):

$$
q_\phi(z \mid x) \approx p(z \mid x), \quad \log p(x) \geq \mathbb{E}_{q}[\log p(x|z)] - \mathrm{KL}(q \| p(z))
$$
> **Readable form:** Neural encoder approximates posterior; ELBO lower-bounds log likelihood - variational inference.

---

## Approximate Inference Families

| Method | Idea | Deep learning instance |
|--------|------|------------------------|
| Variational | Optimize tractable $q$ | VAE, mean-field |
| MCMC | Sample from posterior | Boltzmann machines, diffusion |
| Loopy BP | Iterative messages | Some structured prediction |
| Amortized | Share inference network across x | VAE encoder, RNN |

Chapter 17 ([Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md)) expands sampling; this section previews connections.

---

## MAP vs Marginal Inference

**MAP** picks single best assignment - can differ from **marginal** decisions:

$$
x^*_{\text{MAP}} = \arg\max_x p(x \mid \text{evidence}) \neq \arg\max_i p(x_i = 1 \mid \text{evidence})
$$
> **Readable form:** Joint most likely configuration may not align with per-variable marginal winners - coupling matters.

Structured prediction (CRFs, Section 16.8) often optimizes MAP via dynamic programming on chains/trees.

---

## Code Example: Forward Algorithm (HMM)

```python
import numpy as np

def forward_log(alpha_prev, obs_t, A, B):
    """alpha_t(j) = P(s_t=j, o_{1:t}); log domain for stability."""
    # alpha_prev: (S,), A: transition (S,S), B: emission (S, O)
    log_A = np.log(A + 1e-30)
    log_B = np.log(B[:, obs_t] + 1e-30)
    log_alpha = log_B + np.logaddexp.reduce(log_A + alpha_prev[:, None], axis=0)
    return log_alpha

# Exact inference exploits chain structure - not feasible on arbitrary dense BNs
```

Compare to neural `encoder(x)` returning $q(z|x)$ in one forward pass - amortized cost $O(1)$ per query after training.

---

## Junction Tree Intuition

For graphs with **bounded treewidth**, **junction tree** algorithm clusters variables into super-nodes:

$$
p(x) = \frac{\prod_C \alpha(C)}{\prod_S \beta(S)}
$$
> **Readable form:** Message passing on clique tree computes exact marginals - treewidth measures largest clique minus one after triangulation.

When treewidth explodes (dense graphs), exact inference fails - motivates variational and MCMC ([Chapter 17](../chapter-17-monte-carlo-methods/README.md)).

| Treewidth | Inference |
|-----------|-----------|
| 1 (tree) | Linear time BP |
| Small constant | Junction tree tractable |
| Large | Approximate only |

---

## Worked Example: Marginal on Chain BN

Chain $X_1 \to X_2 \to X_3$, all binary. Compute $p(X_2)$ by summing $X_1, X_3$:

$$
p(x_2) = \sum_{x_1, x_3} p(x_1) p(x_2 \mid x_1) p(x_3 \mid x_2)
$$
> **Readable form:** Sum out x₁ and x₃ - only 4 terms for binary triple - illustrates variable elimination before treewidth blowup.

For length-$T$ chain HMM, naive joint is $O(2^T)$; forward algorithm is $O(T S^2)$.

---

## Tradeoff Summary

| Query | Exact method | When intractable |
|-------|--------------|------------------|
| Marginal on tree | Belief propagation | Loopy BP approx |
| Posterior on BN | Variable elimination | Variational / MCMC |
| MAP sequence | Viterbi / max-product | ILP heuristics |
| Deep latent z | - | Amortized VAE encoder |

---

## Inference in Undirected Models

Marginals require $Z$:

$$
p(x_i) = \frac{1}{Z} \sum_{x_{\setminus i}} \exp(-E(x))
$$
> **Readable form:** Even single-variable marginal sums over all other configurations - MCMC or variational approximations needed.

Contrastive divergence trains RBMs without computing Z exactly ([Section 16.7](./section-07-deep-learning-as-graphical-models.md)).

---

## Connection to Course 4

Inference is the engine of generative deep learning:

- **VAEs** ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - variational + amortized inference
- **GANs** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - sidestep explicit inference; generator samples directly
- **Diffusion** ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - reverse-time inference as iterative denoising
- **EBMs** ([Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) - MCMC inference at sample time

Multimodal models ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) infer cross-modal alignment via contrastive learning.

---

## Common Pitfalls

1. **Using MAP when marginals needed** - underestimates uncertainty.
2. **Loopy BP without convergence check** - wrong beliefs.
3. **Ignoring log-domain underflow** - forward algorithm in probability space fails.
4. **Assuming VAE ELBO is exact likelihood** - gap when q is poor.
5. **MCMC too short** - biased marginals (Chapter 17).

---

## Key Takeaways

1. Inference computes marginals, conditionals, or MAP from joint models given evidence.
2. Exact methods exploit tree/low-treewidth structure; general inference is hard.
3. Variational, MCMC, and amortized inference are the main approximate toolkits.
4. Deep models embed inference in encoders (VAE) or generators (GAN, diffusion).
5. Undirected models add partition function difficulty to inference.

---

## Reflection Questions

1. Why is inference on general BN #P-hard?
2. Write forward-backward complexity for HMM with T steps, S states.
3. What does amortized inference buy at test time?
4. When does MAP differ from marginal argmax per variable?
5. How does diffusion reverse process relate to inference?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Course 3 - [Chapter 17 - Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md)
- Course 4 - [Variational Autoencoders](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)

---

**Previous:** [Section 16.4 - Conditional Independence](./section-04-conditional-independence.md)  
**Next:** [Section 16.6 - Sampling Methods Preview](./section-06-sampling-methods-preview.md)



