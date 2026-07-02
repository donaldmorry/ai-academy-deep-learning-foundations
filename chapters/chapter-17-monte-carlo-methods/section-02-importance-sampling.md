# Section 17.2: Importance Sampling

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17.2  
> **Prerequisites:** [Section 17.1](./section-01-sampling-and-monte-carlo.md); [Chapter 16 - Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md); [Chapter 03 - Probability and Information Theory](../chapter-03-probability-information-theory/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Sampling from the Wrong Distribution

Goodfellow asks: when we cannot sample from $p(x)$ but can evaluate $p(x)$ up to a constant, we introduce a **proposal** distribution $q(x)$ we can sample from:

$$
\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q}\!\left[\frac{p(x)}{q(x)} f(x)\right]

$$
> **Readable form:** Reweight samples from q by the importance weight p(x)/q(x).


The **importance sampling** estimator:

$$
\hat{s}_q = \frac{1}{n} \sum_{i=1}^n \frac{p(x^{(i)})}{q(x^{(i)})} f(x^{(i)}), \quad x^{(i)} \sim q

$$
> **Readable form:** Average f(x) times importance weight at samples drawn from q.


---

## Self-Normalized Importance Sampling

When $p$ is known only up to $\tilde{p}(x) = p(x)\, Z$:

$$
w_i = \frac{\tilde{p}(x^{(i)}) / q(x^{(i)})}{\sum_j \tilde{p}(x^{(j)}) / q(x^{(j)})}

$$
> **Readable form:** Normalize weights so they sum to 1 - no need to know Z.


$$
\hat{s} = \sum_{i=1}^n w_i\, f(x^{(i)})

$$
> **Readable form:** Weighted average of f using normalized importance weights.


---

## Optimal Proposal

The variance-minimizing $q^*$ (optimal importance sampling) concentrates on regions where $|f(x)|\, p(x)$ is large - but depends on $f$ and is usually impractical. In practice, choose $q$ close to $p$ with heavier tails.

---

## Weight Degeneracy

When $p$ and $q$ differ greatly in high dimensions, **one weight dominates** - effective sample size collapses:

$$
n_{\text{eff}} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}

$$
> **Readable form:** Effective sample size measures how many unbiased samples your weighted set is worth.


| Symptom | Cause |
|---------|-------|
| One huge weight | $q$ misses mass of $p$ |
| High variance estimate | Proposals in low-$p$ regions |
| $n_{\text{eff}} \ll n$ | Weight degeneracy |

This is why naive importance sampling fails for high-dimensional partition function estimation unless proposals are carefully designed (Chapter 18: annealed importance sampling).

---

## Variance Reduction (Brief)

- **Control variates** - subtract known expectation component
- **Antithetic sampling** - paired negative correlation samples
- **Multiple proposals** - mixture $q$

```python
import numpy as np

def importance_sampling(f, p_tilde, q_sample, q_density, n=10_000, rng=None):
    rng = rng or np.random.default_rng(0)
    xs = [q_sample(rng) for _ in range(n)]
    log_w = np.array([np.log(p_tilde(x)) - np.log(q_density(x) + 1e-300) for x in xs])
    log_w -= log_w.max()  # numerical stability
    w = np.exp(log_w)
    w /= w.sum()
    return np.sum(w * np.array([f(x) for x in xs]))
```

---

## Role in Deep Learning

Importance sampling estimates expectations under model distributions during training and evaluates partition functions. When degeneracy strikes, MCMC or variational methods take over (Chapters 18-19).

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

1. Using importance sampling without monitoring effective sample size.
2. Choosing q with lighter tails than p - misses crucial mass.
3. Treating weighted samples as i.i.d. in variance formulas.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Easy proposal | Simple q | Weight degeneracy |
| Variance | Near-optimal q | Hard to design / sample |

---

## Key Takeaways

1. Importance sampling reweights samples from a proposal q to estimate expectations under p.
2. Self-normalized weights handle unknown partition functions.
3. Weight degeneracy reduces effective sample size in high dimensions.
4. Optimal q depends on f and p - rarely available in closed form.
5. AIS and tempered proposals address degeneracy for partition functions.

---

## Reflection Questions

1. Derive the importance sampling identity using p(x)f(x) = q(x) * p(x)/q(x) * f(x).
2. What is self-normalized importance sampling and when is it needed?
3. Define effective sample size and why it matters.
4. When does importance sampling fail?
5. How does optimal importance sampling relate to variance?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 18 - Partition Function](../chapter-18-partition-function/README.md)

---

**Next:** [Section 17.3 - Markov Chain Monte Carlo](./section-03-markov-chain-monte-carlo.md)




