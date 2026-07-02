# Section 17.5: Gibbs Sampling

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17.5  
> **Prerequisites:** [Section 17.4](./section-04-metropolis-hastings.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Coordinate-Wise Updates

**Gibbs sampling** is a special MCMC method that updates one variable (or block) at a time from its **full conditional** given all others:

$$
x_i^{(t+1)} \sim p(x_i \mid x_{\setminus i}^{(t+1)}, x_{>i}^{(t)})

$$
> **Readable form:** Resample each coordinate from its conditional given current values of all other variables.


Each Gibbs step always accepts - the proposal is drawn from the exact conditional. Satisfies detailed balance when implemented correctly.

---

## Connection to Markov Blankets

In graphical models, $p(x_i \mid x_{\setminus i})$ depends only on the **Markov blanket** of $x_i$ (Section 16.4) - simplifying each update.

For MRFs: condition on neighbors. For BNs: condition on parents, children, and co-parents.

---

## Block Gibbs

Update **blocks** of variables jointly when their joint conditional is tractable:

$$
x_B^{(t+1)} \sim p(x_B \mid x_{\bar{B}}^{(t)})

$$
> **Readable form:** Block update: resample a set B together given the rest.


RBM **block Gibbs** alternates:

$$
h^{(t+1)} \sim p(h \mid v^{(t)}), \quad v^{(t+1)} \sim p(v \mid h^{(t+1)})

$$
> **Readable form:** Alternate sampling all hiddens given visibles, then all visibles given hiddens.


---

## Data Augmentation Connection

Gibbs sampling on augmented models (introduce auxiliary variables) can simplify conditionals - technique in classical PGMs and some deep generative training schemes.

---

## Gibbs vs Metropolis-Hastings

| Aspect | Gibbs | MH |
|--------|-------|-----|
| Acceptance | Always 1 for exact conditionals | May reject |
| Requires | Easy full conditionals | General proposal + $p$ eval |
| Speed per step | Can be slow if many variables | One proposal per step |
| RBM | Natural block Gibbs | Possible but unnecessary |

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def rbm_gibbs_step(v, h, W, b, c, rng):
    # Binary RBM: one hidden then one visible update
    h = rng.random(len(c)) < sigmoid(c + v @ W)
    v = rng.random(len(b)) < sigmoid(b + h @ W.T)
    return v.astype(float), h.astype(float)
```

---

## Mixing in High Dimensions

Gibbs can be very slow when variables are strongly coupled - each coordinate move is tiny. Color updates in image MRFs mix slowly; block updates help. Goodfellow notes Gibbs is practical for RBMs but not for deep stacks without approximations.

**Random-scan Gibbs** permutes update order each sweep to reduce periodic artifacts. **Blocking** visible and hidden units in RBMs is the standard deep-learning compromise: only two blocks per iteration, but each block is high-dimensional. For image MRFs, updating **checkerboard** color groups doubles block size while preserving tractable conditionals. In practice, always log both **per-sweep** and **per-second** metrics: a method with cheap steps but slow mixing may lose to fewer, more global updates.

### Gibbs acceptance rate

Unlike Metropolis-Hastings, a standard Gibbs step that samples from the **exact** full conditional has acceptance probability one. Approximate Gibbs - using learned surrogates for conditionals - reintroduces bias and should be validated against short exact chains on toy models.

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

1. Using approximate conditionals without correcting bias.
2. Updating variables in fixed order creating slow periodic trajectories - consider random scan.
3. Assuming Gibbs mixes fast because each step accepts.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Update granularity | Scalar Gibbs | Block Gibbs - fewer but costlier steps |
| RBM training | Block Gibbs | Metropolis on joint space |

---

## Key Takeaways

1. Gibbs sampling updates each variable from its full conditional.
2. Full conditionals depend only on the Markov blanket in graphical models.
3. Block Gibbs updates groups of variables - natural for RBMs.
4. Gibbs always accepts when conditionals are exact.
5. Strong coupling can make coordinate Gibbs mix slowly.

---

## Reflection Questions

1. Write the Gibbs update for variable x_i.
2. Why does Gibbs use only the Markov blanket?
3. Describe block Gibbs for an RBM.
4. When is Gibbs preferred over Metropolis-Hastings?
5. What is the acceptance probability of a Gibbs step?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 20 - RBMs](../chapter-20-deep-generative-models/section-01-restricted-boltzmann-machines.md)

---

**Next:** [Section 17.6 - Convergence Diagnostics](./section-06-convergence-diagnostics.md)




