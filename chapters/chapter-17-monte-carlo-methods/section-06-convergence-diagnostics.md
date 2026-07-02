# Section 17.6: Convergence Diagnostics

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17.6  
> **Prerequisites:** [Section 17.5](./section-05-gibbs-sampling.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Trusting MCMC Output

MCMC samples are **correlated** and **non-stationary** initially. Goodfellow stresses diagnosing convergence before using samples for expectations.

---

## Burn-In

Early chain states depend on initialization $x^{(0)}$, not $p$. **Burn-in** discards the first $B$ samples:

$$
\hat{s} = \frac{1}{T - B} \sum_{t=B+1}^T f(x^{(t)})

$$
> **Readable form:** Throw away early transient, average f over the remainder.


Burn-in length depends on mixing time - no universal rule; use diagnostics.

---

## Trace Plots

Plot $x^{(t)}$ (or scalar summaries) vs iteration $t$. Healthy traces look **stationary** - no drift, no stuck periods. Compare multiple chains from **different initializations**.

```
Bad:  ----/\----/\----     (stuck in modes)
Good:  ~~~~~~~~~~~~~~~     (fuzzy stationary band)
```

---

## Autocorrelation

**Autocorrelation** at lag $k$ measures dependence between $x^{(t)}$ and $x^{(t+k)}$:

$$
\rho_k = \frac{\mathrm{Cov}(x^{(t)}, x^{(t+k)})}{\mathrm{Var}(x^{(t)})}

$$
> **Readable form:** High autocorrelation means successive samples are redundant.


High $\rho_k$ → need more steps per effective independent sample.

---

## Effective Sample Size (ESS)

$$
n_{\text{eff}} = \frac{n}{1 + 2\sum_{k=1}^{K} \rho_k}

$$
> **Readable form:** ESS estimates how many independent samples your correlated chain is worth.


Report estimates with ESS, not just raw $n$. If $n_{\text{eff}} = 50$ from 10,000 steps, your precision is like 50 i.i.d. draws.

| Diagnostic | What it detects |
|------------|-----------------|
| Burn-in | Initialization bias |
| Trace plot | Non-stationarity, stuck chains |
| Autocorrelation | Redundant samples |
| ESS | Usable sample count |
| Gelman-Rubin $\hat{R}$ | Multi-chain disagreement |

---

## Practical Workflow

1. Run **multiple chains** from dispersed starts
2. Inspect **trace plots** and $\hat{R}$ (Gelman-Rubin; $\hat{R} \approx 1$ is good)
3. Discard **burn-in**
4. Compute **ESS** for quantities of interest
5. Report **Monte Carlo standard error** with autocorrelation correction

```python
import numpy as np

def autocorr_1d(x, max_lag=100):
    x = x - x.mean()
    var = (x ** 2).mean()
    return [np.correlate(x[:-k], x[k:])[0] / ((len(x)-k) * var + 1e-12)
            for k in range(1, max_lag + 1)]

def effective_sample_size(x, max_lag=100):
    rhos = autocorr_1d(x, max_lag)
    tau = 1 + 2 * sum(rhos)
    return len(x) / max(tau, 1e-8)
```

---

## Deep Learning Context

Contrastive divergence uses **very short** chains - not meant to reach stationarity. Diagnostics distinguish **training-time MCMC approximations** from **inference-time** sampling where convergence matters.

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

1. Discarding too little burn-in - biased estimates.
2. Running one chain only - cannot detect non-convergence.
3. Reporting 100,000 iterations without ESS - misleading precision.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Diagnostics cost | Multiple long chains | Single short chain - risky |
| Precision | High ESS | More compute / better proposals |

---

## Key Takeaways

1. Burn-in removes initialization bias from MCMC chains.
2. Trace plots reveal stuck chains and non-stationarity.
3. Autocorrelation reduces effective sample size below raw iteration count.
4. ESS quantifies usable independent samples from correlated chains.
5. Multi-chain diagnostics (R-hat) detect failed convergence.

---

## Reflection Questions

1. What is burn-in and why is it needed?
2. How do trace plots help assess MCMC?
3. Define autocorrelation in the MCMC context.
4. What is effective sample size?
5. Why might CD-1 not require long burn-in?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Gelman, A., & Rubin, D. (1992). Inference from iterative simulation using multiple sequences.

---

**Next:** [Section 17.7 - MCMC in Deep Learning](./section-07-mcmc-in-deep-learning.md)




