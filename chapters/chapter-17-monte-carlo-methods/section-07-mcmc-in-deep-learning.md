# Section 17.7: MCMC in Deep Learning

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 17.5  
> **Prerequisites:** [Section 17.6](./section-06-convergence-diagnostics.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## MCMC Meets Energy-Based Training

Goodfellow connects MCMC to training **undirected** models - especially RBMs - where the log-likelihood gradient requires expectations under the model distribution:

$$
\nabla_\theta \log p(x; \theta) = \mathbb{E}_{p_{\text{data}}}\!\left[\nabla_\theta \log \tilde{p}(x)\right] - \mathbb{E}_{p_{\text{model}}}\!\left[\nabla_\theta \log \tilde{p}(x)\right]

$$
> **Readable form:** Positive phase uses data; negative phase needs samples from the model - MCMC target.


The **negative phase** requires sampling from $p_{\text{model}}$ - MCMC's job. Exact MCMC at every gradient step is prohibitive for large models.

---

## Contrastive Divergence (CD)

**CD-k** runs only $k$ steps of Gibbs sampling starting from data points:

$$
\Delta\theta \propto \mathbb{E}_{p_{\text{data}}}\!\left[\nabla_\theta \log \tilde{p}(x)\right] - \mathbb{E}_{\hat{p}^{(k)}}\!\left[\nabla_\theta \log \tilde{p}(x)\right]

$$
> **Readable form:** CD-1: one Gibbs step from data - cheap but biased approximation to true gradient.


CD-1 is fast but **biased** - does not wait for equilibrium. Still enabled historical RBM training at scale.

| Method | Negative phase | Cost | Bias |
|--------|---------------|------|------|
| Exact MCMC | Full mixing | Prohibitive | Low |
| CD-1 | 1 Gibbs step | Cheap | Higher |
| PCD | Persistent chains | Moderate | Lower than CD-1 |

---

## Persistent Contrastive Divergence (PCD)

Maintain **persistent** Markov chains across gradient updates - chains explore $p_{\text{model}}$ over time instead of restarting from data each step. Better negative phase estimates; still approximate.

---

## Limitations at Scale

Goodfellow §17.5: MCMC suffers when modes are **numerous and well-separated**, especially in **high dimensions**. Deep generative models today largely **avoid** per-step MCMC:

- **Autoregressive** models - exact sampling via ancestral methods
- **VAEs** - variational instead of MCMC
- **GANs** - no explicit $p(x)$
- **Diffusion** - fixed forward-noise process; generation via learned reverse steps

MCMC remains relevant for **Bayesian neural networks** (small scale), **EBM fine-tuning**, and **partition function estimation** (Chapter 18).

```python
# Conceptual CD-1 gradient step for RBM (not full implementation)
def cd1_update(v_data, W, b, c, lr, rng):
    h0 = sample_h_given_v(v_data, W, c, rng)
    v1 = sample_v_given_h(h0, W, b, rng)
    h1 = sample_h_given_v(v1, W, c, rng)
    # positive stats from (v_data, h0); negative from (v1, h1)
    dW = np.outer(v_data, h0) - np.outer(v1, h1)
    return W + lr * dW  # plus momentum, weight decay, etc.
```

---

## When MCMC in DL Still Matters

- Estimating **log Z** for model comparison (AIS, Chapter 18)
- **Langevin dynamics** sampling in energy-based generative models (Course 4)
- **Posterior sampling** over weights (small Bayesian nets)
- **Research** on tractable alternatives to CD

The trend: design models where **generation does not require long MCMC** at inference time.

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

1. Treating CD-1 gradients as unbiased - they are approximations.
2. Running full MCMC inside every training step of a large model.
3. Ignoring mode collapse when using short MCMC chains for evaluation.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Training speed | CD-1 / PCD | Exact MCMC negative phase |
| Model design | Autoregressive / VAE | Undirected + MCMC generation |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Contrastive divergence | ../18-partition-function/03-contrastive-divergence.md |
| Langevin sampling | ../../../course-04-generative-deep-learning/chapters/07-energy-based-models/README.md |

---

## Key Takeaways

1. RBM log-likelihood gradients need model expectations - a negative phase sampling problem.
2. CD-k approximates the negative phase with k Gibbs steps from data.
3. PCD maintains persistent chains for better negative phase estimates.
4. MCMC mixing fails in high-D multimodal model distributions.
5. Modern generative models often avoid per-step MCMC by architectural design.

---

## Reflection Questions

1. What is the positive vs negative phase in RBM training?
2. How does CD-1 differ from exact MCMC training?
3. What is persistent contrastive divergence?
4. Why does Goodfellow warn about separated modes in high dimensions?
5. Name two modern generative approaches that avoid MCMC at generation time.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 17. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 18 - Contrastive Divergence](../chapter-18-partition-function/section-03-contrastive-divergence.md)
- [Course 4 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)

---

**Next:** [Section 17.8 - Ancestral vs MCMC Sampling](./section-08-ancestral-vs-mcmc-sampling.md)
