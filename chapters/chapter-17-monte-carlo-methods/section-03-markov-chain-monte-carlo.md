# Section 17.3: Markov Chain Monte Carlo

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17.3  
> **Prerequisites:** [Section 17.2](./section-02-importance-sampling.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Building Dependent Samples That Target p

When we cannot sample i.i.d. from $p(x)$, **Markov Chain Monte Carlo** constructs a Markov chain $x^{(1)}, x^{(2)}, \ldots$ whose stationary distribution is $p(x)$.

Goodfellow: MCMC trades **independent samples** for **sequential samples** that asymptotically represent $p$.

---

## Markov Chains

A Markov chain satisfies the **Markov property**:

$$
p(x^{(t+1)} \mid x^{(t)}, x^{(t-1)}, \ldots) = p(x^{(t+1)} \mid x^{(t)})

$$
> **Readable form:** The next state depends only on the current state, not the full history.


Transition operator $T(x' \mid x)$ defines the chain. Stationary distribution $p$ satisfies:

$$
p(x') = \sum_x p(x)\, T(x' \mid x)

$$
> **Readable form:** If the chain is at equilibrium, one more step does not change the distribution.


---

## Detailed Balance (Sufficient Condition)

**Detailed balance** implies stationarity:

$$
p(x)\, T(x' \mid x) = p(x')\, T(x \mid x')

$$
> **Readable form:** Probability flow from x to x-prime equals flow from x-prime to x at equilibrium.


Metropolis-Hastings and Gibbs kernels are designed to satisfy detailed balance with target $p$.

---

## Ergodicity

For estimates to converge, the chain must be **ergodic**: explore the state space sufficiently. Requirements (informally):

1. **Irreducibility** - can reach any state from any state
2. **Aperiodicity** - no deterministic cycles

Violations → biased estimates stuck in one mode.

---

## MCMC Estimator

After burn-in, use samples to estimate expectations:

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{T} \sum_{t=1}^T f(x^{(t)})

$$
> **Readable form:** Average f along the chain - samples are correlated, so effective n matters.


Unlike i.i.d. Monte Carlo, consecutive samples are **correlated** - variance analysis requires effective sample size (Section 17.6).

---

## Comparison to Direct Sampling

| Property | i.i.d. Monte Carlo | MCMC |
|----------|-------------------|------|
| Sample dependence | Independent | Correlated |
| Requires | Sample from $p$ | Evaluate $p(x)$ (unnormalized OK) |
| Convergence | Per-sample $1/\sqrt{n}$ | Asymptotic; mixing time varies |
| High-D multimodal | N/A if can sample | Often fails to mix |

---

## Preview

Sections 17.4-17.5 implement Metropolis-Hastings and Gibbs. Section 17.7 applies MCMC to RBM training via contrastive divergence. Goodfellow warns: MCMC struggles with well-separated modes in high dimensions - a core limitation for deep generative training.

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

1. Using initial transient samples without burn-in.
2. Assuming any Markov chain converges quickly in high dimensions.
3. Ignoring that evaluating p is not enough - mixing matters.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Target access | MCMC with unnormalized p | Exact i.i.d. sampling |
| Mode coverage | Tempered / parallel chains | Single-chain random walk |

---

## Key Takeaways

1. MCMC constructs a Markov chain whose stationary distribution is the target p.
2. Detailed balance is a sufficient condition for stationarity.
3. Ergodicity (irreducibility + aperiodicity) enables consistent estimates.
4. MCMC samples are correlated - not equivalent to i.i.d. Monte Carlo.
5. High-dimensional multimodal targets are challenging for MCMC mixing.

---

## Reflection Questions

1. What is the Markov property?
2. State the detailed balance condition and why it implies stationarity.
3. What does ergodicity mean intuitively?
4. How does MCMC differ from direct Monte Carlo sampling?
5. Why are correlated samples problematic for variance estimation?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 16 - Sampling Preview](../chapter-16-structured-probabilistic-models/section-06-sampling-methods-preview.md)

---

**Next:** [Section 17.4 - Metropolis-Hastings](./section-04-metropolis-hastings.md)
