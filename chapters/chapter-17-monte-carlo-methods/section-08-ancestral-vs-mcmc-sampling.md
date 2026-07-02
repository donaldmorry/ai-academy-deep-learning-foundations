# Section 17.8: Ancestral vs MCMC Sampling

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17  
> **Prerequisites:** [Section 17.7](./section-07-mcmc-in-deep-learning.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Two Sampling Regimes in Generative Deep Learning

Goodfellow's Chapter 17 and the structured models of Chapter 16 culminate in a practical decision: **when can we generate with fast ancestral passes, and when must we iterate MCMC?**

---

## Ancestral Sampling

**Requirements:**

1. Directed factorization (Bayesian network or autoregressive model)
2. Ability to sample each conditional $p(x_i \mid \mathrm{Pa}(x_i))$ efficiently

**Properties:**

- Samples are **i.i.d.** (each forward pass independent)
- **Exact** from the model (no burn-in)
- **Fast** at inference - one topological pass

Examples:

$$
p(x) = \prod_{i=1}^d p(x_i \mid x_{<i}) \quad \text{(PixelRNN, GPT)}

$$
> **Readable form:** Autoregressive models sample one dimension at a time in order.


VAE generation: $z \sim p(z)$, then $x \sim p(x \mid z)$ - two-stage ancestral sampling.

---

## MCMC Sampling

**Requirements:**

- Ability to evaluate $\tilde{p}(x)$ (unnormalized)
- Transition kernel (Gibbs, MH) with $p$ as stationary distribution

**Properties:**

- Samples are **correlated**; need burn-in and diagnostics
- **Asymptotically exact** from $p$
- **Slow** - many steps per usable sample

Examples: Gibbs on RBMs, Langevin on EBMs, posterior sampling in Bayesian nets.

---

## Decision Guide

| Question | Favor ancestral | Favor MCMC |
|----------|----------------|------------|
| Model type | DAG / autoregressive | Undirected MRF |
| Need i.i.d. samples? | Yes | No (or long chains) |
| Inference latency budget | Low | Can afford iteration |
| Training-time negative phase | N/A | CD / PCD on RBMs |

```
Generative model choice
├── Can factorize directed? ──► Ancestral (fast generation)
├── Undirected / energy-based? ──► MCMC or learned surrogate sampler
└── Implicit (GAN)? ──► Direct pushforward map, no MCMC
```

---

## Hybrid Approaches

- **DBN:** approximate ancestral through directed layers; top RBM may need MCMC
- **Diffusion:** ancestral on noise schedule (forward fixed; reverse learned)
- **Learned samplers:** train a net to amortize MCMC (e.g., generator mimicking equilibrium)

Goodfellow's research narrative: **avoid intractable computation by design** when possible; use MCMC where the model class demands it and approximate when exact mixing is too costly.

---

## Chapter 17 Synthesis

| Tool | Role |
|------|------|
| Monte Carlo | Unbiased expectation estimates |
| Importance sampling | Reweight proposals; estimate Z with care |
| MCMC | Sample when $p$ is known up to $Z$ |
| MH / Gibbs | Construct valid Markov kernels |
| Diagnostics | Trust correlated samples |
| CD / PCD | Training-time MCMC shortcuts |

**Next:** Chapter 18 attacks the **partition function** directly - the normalizing constant that makes undirected models hard and motivates all these sampling tricks.

---

## Lab 17 Preview

Sample a 2-D multimodal distribution with MH and Gibbs; compare importance sampling; plot traces and autocorrelation; relate findings to this section's decision guide.

---

## From Goodfellow, Bengio & Courville

Goodfellow et al. emphasize that representation learning and probabilistic structure are not academic sidelines - they explain *why* deep networks work, when pretraining helps, and when sampling-based training fails at scale. Re-read the cited chapter sections alongside this section; the textbook proofs and figures (especially plate notation, relay-race DAGs, and Monte Carlo variance derivations) anchor the shorthand here.

> **Study tip:** For every equation, write the **readable form** in words, then sketch a **tiny numeric example** with two or three variables before returning to high-dimensional intuition.

---

## Worked Micro-Example

Consider a toy problem with three binary variables (or three continuous features discretized). Enumerate the joint states, identify which independences the graph asserts, and compute one marginal or expectation **two ways**: brute-force summation and the method from this section (ancestral sampling, Gibbs, linear probe, etc.). Agreement on a $2^3$ or $3^3$ table builds trust before scaling to image-sized vectors.

```python
import numpy as np

def brute_force_marginal(joint, axis):
    # joint: array indexed by (i,j,k); sum out one axis
    return joint.sum(axis=axis)

def mc_marginal_indicator(samples, axis, value):
    # samples: (n, 3) array of discrete states
    col = samples[:, axis]
    return (col == value).mean()

# Compare brute_force vs mc on toy table - errors should shrink as n grows
```

---

## Implementation Checklist

| Step | Action |
|------|--------|
| 1 | State the target quantity (marginal, expectation, representation) |
| 2 | Choose exact vs approximate method |
| 3 | Implement baseline on toy data |
| 4 | Add diagnostics (ESS, probe accuracy, reconstruction) |
| 5 | Scale only after toy validation |

---

## Historical and Modern Context

The 2006-2012 era relied on greedy unsupervised pretraining and RBMs; the 2020+ era relies on transformers and diffusion with web-scale data. The **principles** in this section - distributed codes, graphical factorization, Monte Carlo variance - persist even as architectures change. When reading new papers, map their contributions back to: *What representation? What graph? What inference or sampling?*

---

## NumPy and PyTorch Bridge

Most ideas in this section appear in both **NumPy prototypes** (above) and **PyTorch chapters** you will use in labs. The workflow is identical: define the graph or representation map, choose exact or approximate inference/sampling, validate on toy data, then scale. Keep random `seed` fixed when comparing estimators; report mean $\pm$ standard error over at least five independent runs for Monte Carlo exercises.

```python
# PyTorch: extract representations for linear probe
import torch

@torch.no_grad()
def extract_features(model, loader, device="cpu"):
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        h = model.encode(x.to(device))  # or penultimate layer
        feats.append(h.cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)
```

When moving from NumPy to GPU tensors, watch **batch dimension**, **dtype** (`float32` vs `float64` - MCMC often prefers float64 on CPU), and whether gradients are needed (`torch.no_grad()` for probes and sampling).

---

## Common Exam-Style Questions

1. Define the key term introduced in this section without using jargon.
2. Identify one scenario where the section's main method fails and name a fallback.
3. Compare compute and statistical efficiency to the alternative covered in the tradeoff table.
4. Draw the smallest graph or network diagram that illustrates the idea.
5. Connect the section to one prior chapter and one later chapter in Course 3.



---

## Common Pitfalls

1. Using MCMC for generation when an equivalent autoregressive model exists.
2. Assuming VAE samples are exact model samples - decoder + prior is ancestral but approximate posterior.
3. Ignoring burn-in when comparing MCMC-based generators to GANs.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Generation speed | Ancestral autoregressive | MCMC equilibrium samples |
| Model class | Directed tractable | Undirected expressive energy |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Partition function | ../18-partition-function/README.md |
| Autoregressive models | ../20-deep-generative-models/05-nade-and-autoregressive-models.md |

---

## Key Takeaways

1. Ancestral sampling applies to DAGs with tractable conditionals - fast, exact, i.i.d.
2. MCMC targets undirected models where Z is unknown - slow, correlated samples.
3. Autoregressive and VAE generation use ancestral methods.
4. RBMs and EBMs at generation or training often need MCMC or approximations.
5. Modern design favors models with fast ancestral generation when possible.

---

## Reflection Questions

1. List three requirements for ancestral sampling.
2. When is MCMC required instead of ancestral sampling?
3. Compare sample quality and cost for autoregressive vs RBM generation.
4. What hybrid approach does a DBN use?
5. Why does Chapter 18 follow Chapter 17 in the course sequence?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 18 - The Partition Function](../chapter-18-partition-function/README.md)
- [Chapter 17 Lab](./section-lab-17-monte-carlo-methods.md)

---

**Next:** [Chapter 18 - The Partition Function](../chapter-18-partition-function/README.md) → [Section 18.1](../chapter-18-partition-function/section-01-the-partition-function-challenge.md)




