# Section 17.1: Sampling and Monte Carlo

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17.1  
> **Prerequisites:** [Chapter 16 - Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md); [Chapter 03 - Probability and Information Theory](../chapter-03-probability-information-theory/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Why Sample?

Goodfellow opens Chapter 17 by distinguishing **Las Vegas** algorithms (always correct, random runtime) from **Monte Carlo** algorithms (approximate answer, error reducible with more compute). Many machine learning quantities are sums or integrals too expensive to compute exactly - Monte Carlo provides unbiased or consistent estimators.

Sampling is used to:

1. **Approximate intractable sums/integrals** (partition functions, posteriors)
2. **Subsume costly training sums** (minibatch SGD as Monte Carlo on data)
3. **Generate from learned models** (synthesis as the goal)

---

## Monte Carlo Estimation

Rewrite a sum or integral as an expectation under $p(x)$:

$$
s = \sum_x p(x)\, f(x) = \mathbb{E}_{x \sim p}[f(x)]

$$
> **Readable form:** The target sum s equals the expected value of f(x) when x is drawn from p.


Draw $n$ i.i.d. samples $x^{(1)}, \ldots, x^{(n)} \sim p$ and form:

$$
\hat{s}_n = \frac{1}{n} \sum_{i=1}^n f(x^{(i)})

$$
> **Readable form:** Monte Carlo estimator: average f at n random samples from p.


---

## Unbiasedness and the Law of Large Numbers

Goodfellow shows $\mathbb{E}[\hat{s}_n] = s$ - **unbiased**. By the law of large numbers, if $\mathrm{Var}[f(x)] < \infty$:

$$
\hat{s}_n \xrightarrow{\text{a.s.}} s \quad \text{as } n \to \infty

$$
> **Readable form:** With enough samples, the estimate converges almost surely to the true value.


---

## Variance and Error Bars

$$
\mathrm{Var}[\hat{s}_n] = \frac{\mathrm{Var}[f(x)]}{n}

$$
> **Readable form:** Variance shrinks as one over n - quadruple samples halves standard error.


The central limit theorem gives approximate confidence intervals: $\hat{s}_n \pm z_{\alpha/2} \sqrt{\widehat{\mathrm{Var}}[f]/n}$.

| Samples $n$ | Std error scaling |
|-------------|-------------------|
| $n$ | $1/\sqrt{n}$ |
| $4n$ | Half the error |

```python
import numpy as np

def monte_carlo_estimate(samples_fx):
    # samples_fx: array of f(x^(i)) values
    n = len(samples_fx)
    mean = samples_fx.mean()
    se = samples_fx.std(ddof=1) / np.sqrt(n)
    return mean, se

# Example: E[X^2] for X ~ N(0,1) equals 1
rng = np.random.default_rng(0)
fx = rng.standard_normal(100_000) ** 2
print(monte_carlo_estimate(fx))
```

---

## Monte Carlo Integration

For continuous $x$:

$$
s = \int p(x) f(x)\, dx \approx \frac{1}{n} \sum_{i=1}^n f(x^{(i)}), \quad x^{(i)} \sim p

$$
> **Readable form:** Integral version: sample from density p and average f.


High-dimensional integration - ubiquitous in Bayesian deep learning - is often **easier** by Monte Carlo than grid methods whose cost grows exponentially in dimension.

---

## When Direct Sampling Fails

We need $p(x)$ we can sample from. If not (typical for undirected models with unknown $Z$), use **importance sampling** (Section 17.2) or **MCMC** (Section 17.3). Goodfellow's roadmap: sample directly when possible; otherwise build a Markov chain targeting $p$.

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

1. Using too few samples without reporting standard error.
2. Assuming samples are i.i.d. when drawn from MCMC (Section 17.6).
3. Applying Monte Carlo in very low dimensions where quadrature is exact and faster.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Easy p(x) | Direct Monte Carlo | MCMC when sampling is hard |
| Variance | More samples | Better proposal / importance sampling |

---

## Key Takeaways

1. Monte Carlo approximates expectations by averaging over random samples.
2. The estimator is unbiased; variance decreases as O(1/n).
3. Law of large numbers and CLT justify convergence and confidence intervals.
4. Monte Carlo integration scales better than grids in high dimensions.
5. Direct sampling requires a tractable sampling mechanism for p(x).

---

## Reflection Questions

1. What is the difference between Las Vegas and Monte Carlo algorithms?
2. Prove that the Monte Carlo estimator is unbiased.
3. How does standard error scale with sample count?
4. Give three uses of sampling in machine learning from Goodfellow.
5. When is Monte Carlo integration preferred over numerical quadrature?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 03 - Probability](../chapter-03-probability-information-theory/README.md)
- [GLOSSARY - Maximum Likelihood Estimation](../../GLOSSARY.md#maximum-likelihood-estimation)

---

**Next:** [Section 17.2 - Importance Sampling](./section-02-importance-sampling.md)




