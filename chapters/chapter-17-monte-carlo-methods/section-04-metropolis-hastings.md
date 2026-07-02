# Section 17.4: Metropolis-Hastings

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17.4  
> **Prerequisites:** [Section 17.3](./section-03-markov-chain-monte-carlo.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## The Universal MCMC Kernel

**Metropolis-Hastings** (MH) proposes a move $x' \sim q(x' \mid x)$ and accepts with probability:

$$
A(x' \mid x) = \min\!\left(1,\; \frac{p(x')\, q(x \mid x')}{p(x)\, q(x' \mid x)}\right)

$$
> **Readable form:** Accept proposed x-prime with probability depending on density ratios - always accept if proposal improves p.


If rejected, the chain stays at $x$. This kernel satisfies detailed balance with target $p$.

---

## Metropolis Algorithm (Symmetric Proposal)

When $q(x' \mid x) = q(x \mid x')$ (random walk proposals):

$$
A(x' \mid x) = \min\!\left(1,\; \frac{p(x')}{p(x)}\right)

$$
> **Readable form:** Symmetric random walk: accept if new state has higher or equal probability.


Only need **ratios** $p(x')/p(x)$ - unnormalized $\tilde{p}$ suffices because $Z$ cancels.

---

## Random Walk Proposals

Common choice: $x' = x + \epsilon$, $\epsilon \sim \mathcal{N}(0, \sigma^2 I)$.

| Proposal scale $\sigma$ | Behavior |
|------------------------|----------|
| Too small | High acceptance, slow exploration |
| Too large | Low acceptance, stuck |
| Tuned (~23% acceptance in high-D) | Efficient random walk |

Goodfellow emphasizes **tuning** proposals - poor tuning dominates wall-clock cost.

```python
import numpy as np

def metropolis_hastings(p_tilde, x0, proposal, n_steps, rng=None):
    # Scalar or vector x; proposal(x, rng) -> x'
    rng = rng or np.random.default_rng(0)
    x = np.array(x0, dtype=float)
    samples = []
    for _ in range(n_steps):
        x_prop = proposal(x, rng)
        log_alpha = np.log(p_tilde(x_prop) + 1e-300) - np.log(p_tilde(x) + 1e-300)
        if np.log(rng.uniform()) < log_alpha:
            x = x_prop
        samples.append(x.copy())
    return np.array(samples)
```

---

## Independent vs Random Walk MH

**Independent proposals:** $q(x' \mid x) = q(x')$ - can propose from anywhere; acceptance corrects bias.

**Random walk:** local moves; better for high-D continuous targets where global proposals rarely hit.

---

## High-Dimensional Challenges

In high dimensions, most proposals land in low-probability shells - acceptance rate collapses unless $\sigma$ is tiny, then mixing is glacial. This is central to why naive MCMC fails for training large RBMs and why **contrastive divergence** uses short chains (Section 17.7).

---

## When to Use MH

- Target known up to $Z$
- Gibbs updates are awkward (non-standard conditionals)
- Hybrid Monte Carlo / Langevin extensions (Course 4 EBMs) use gradient-informed proposals

Goodfellow notes that acceptance rate near $0.234$ for high-dimensional random-walk Metropolis is a common rule of thumb - tune $\sigma$ so roughly one in four proposals succeed, then adjust for your target's geometry.

---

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

1. Not tuning proposal scale - acceptance 0.1% or 99% both waste compute.
2. Running too few steps in high-D and declaring convergence.
3. Using MH where Gibbs is natural and more efficient (RBM block updates).

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Proposal design | Random walk - local | Independent - global jumps |
| Acceptance | High - small steps | Low - large steps |

---

## Key Takeaways

1. Metropolis-Hastings accepts proposals with probability min(1, density ratio).
2. Unnormalized p suffices - Z cancels in acceptance ratio.
3. Symmetric random walk MH compares only p(x')/p(x).
4. Proposal tuning critically affects mixing and acceptance rate.
5. High-dimensional targets make random walk MH inefficient without careful design.

---

## Reflection Questions

1. Write the Metropolis-Hastings acceptance probability.
2. Why can we use unnormalized p in the acceptance ratio?
3. What happens if the proposal scale is too large or too small?
4. How does independent MH differ from random walk MH?
5. Why is naive MH impractical for very high-dimensional training?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Metropolis, N., et al. (1953). Equation of state calculations.

---

**Next:** [Section 17.5 - Gibbs Sampling](./section-05-gibbs-sampling.md)
