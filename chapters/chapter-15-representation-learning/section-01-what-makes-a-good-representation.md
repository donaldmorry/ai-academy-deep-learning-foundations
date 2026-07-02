# Section 15.1: What Makes a Good Representation?

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15  
> **Prerequisites:** [Chapter 14 - Autoencoders](../chapter-14-autoencoders/README.md); [Chapter 09 - Convolutional Networks](../chapter-09-convolutional-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Representations Make Tasks Easy or Hard

Goodfellow opens Chapter 15 with a everyday analogy: dividing CCX by VI in Roman numerals is painful, but the same operation is straightforward in Arabic place-value notation. In machine learning, **the choice of representation** can change asymptotic complexity of downstream tasks - from $O(n)$ insertion in a linked list to $O(\log n)$ in a balanced tree.

A [representation learning](../../GLOSSARY.md#representation-learning) algorithm does not merely compress data; it reshapes information so that a subsequent learner - classifier, density model, or policy - can succeed with less data and simpler decision boundaries.

> **Readable form:** A good representation is one that makes the *next* learning task easier, not one that looks pretty in isolation.

---

## Properties of Useful Representations

Goodfellow and colleagues emphasize several properties that recur across successful deep models:

| Property | Meaning | Example in vision |
|----------|---------|-------------------|
| **Invariance** | Stable under nuisance transforms | CNN features invariant to small translations |
| **Disentanglement** | Separate factors of variation | Pose vs lighting vs identity |
| **Smoothness** | Nearby codes → similar semantics | Interpolating latent vectors |
| **Sparsity** | Few active dimensions per example | Sparse coding, ReLU activations |
| **Low dimensionality** | Compress without losing task signal | Bottleneck in autoencoders |

### Invariance

We want representations that discard nuisance variation while preserving task-relevant structure. For image classification, absolute pixel position is often nuisance; object identity is signal.

$$
h = f_\theta(x), \quad \text{ideally } h \approx h' \text{ when } x, x' \text{ differ only by nuisance transforms}

$$
> **Readable form:** The encoder f maps inputs to codes h; good codes stay similar when only irrelevant factors change.


Convolutional weight sharing (Chapter 09) bakes translation equivariance into the architecture. Data augmentation extends invariance to rotation, color jitter, and scale.

### Disentanglement

A **disentangled** representation separates underlying causes: if lighting changes but identity does not, only some coordinates of $h$ should move.

$$
p(x) = \int p(x \mid h)\, p(h), \quad h = (h_1, \ldots, h_k) \text{ with independent factors}

$$
> **Readable form:** Data x is generated from latent factors h; disentanglement means each coordinate of h controls one generative factor.


Unsupervised objectives rarely guarantee disentanglement without inductive bias or weak supervision - an active research area connecting to [generative models](../../GLOSSARY.md#generative-model) in Course 4.

### Smoothness and Sparsity

**Smoothness** means small perturbations in input space map to small changes in representation space - supporting generalization and interpolation. **Sparsity** activates only a subset of units per input, improving interpretability and sometimes statistical efficiency (Olshausen & Field sparse coding).

---

## Supervised vs Unsupervised Representation Learning

Feedforward networks trained with labels perform implicit representation learning: hidden layers reshape data so the final linear classifier can separate classes.

$$
\hat{y} = \mathrm{softmax}(W h^{(L)} + b), \quad h^{(L)} = f_\theta(x)

$$
> **Readable form:** The network learns hidden features h, then a linear head predicts class probabilities.


**Unsupervised** methods (autoencoders, RBMs, contrastive learning) explicitly shape $h$ via reconstruction, density, or invariance objectives. The representation can then transfer to tasks with few labels - the theme of Sections 15.4-15.6.

Goodfellow notes a fundamental tradeoff:

> Preserve as much information about $x$ as possible **versus** attain nice properties (independence, sparsity, low dimension).

---

## Evaluating "Goodness" Before Downstream Tasks

Even without labels, we can ask:

1. Does the representation support linear classification when labels arrive later?
2. Does it cluster semantically similar inputs?
3. Does it enable few-shot transfer?

Section 15.8 formalizes these probes. For now, remember: **goodness is task-relative** - a representation excellent for generation may be suboptimal for fine-grained discrimination.

```python
import numpy as np

def representation_stats(H):
    # H: (n_samples, n_features) hidden activations
    # Pairwise cosine similarity - high off-diagonal may mean poor disentanglement
    H_norm = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
    sim = H_norm @ H_norm.T
    return {
        "mean_activation": H.mean(axis=0),
        "sparsity": (H == 0).mean(),  # exact zeros (e.g. ReLU)
        "avg_pairwise_sim": (sim.sum() - np.trace(sim)) / (sim.size - H.shape[0]),
    }
```

---

## Connection to Autoencoders and CNNs

[Chapter 14](../chapter-14-autoencoders/README.md) showed how bottlenecks and regularizers shape $h$. [Chapter 09](../chapter-09-convolutional-networks/README.md) showed how architectural priors encode spatial structure. This chapter asks the *theoretical* question: what properties should $h$ have, and how do depth and unsupervised learning produce them?

Goodfellow ties representation quality to assumptions about the **data-generating process** - especially latent causes $h$ with $p(x \mid h)$ simple when $h$ is known. Semi-supervised learning (Section 15.6) exploits when $y$ is one such cause.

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

1. Confusing compression with useful structure - low MSE reconstruction ≠ semantic factors.
2. Demanding full invariance to all transforms destroys discriminative signal.
3. Assuming unsupervised learning always discovers human-interpretable factors.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Maximize information | Rich high-dimensional codes | Overfitting nuisance detail |
| Enforce structure | Sparse / independent factors | Loss of task-relevant detail |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Transfer learning in CNNs | ../../../course-01-applied-ml-ai/chapters/10-computer-vision/ (fine-tuning pretrained models) |
| Inductive bias | ../../../course-02-ai-modern-approach/chapters/19-learning-from-examples/ |
| CLIP representations | ../../../course-04-generative-deep-learning/chapters/13-multimodal-models/README.md |

---

## Key Takeaways

1. A good representation makes subsequent learning easier; quality is task-relative.
2. Invariance, disentanglement, smoothness, and sparsity are recurring desiderata.
3. Supervised networks learn representations implicitly; unsupervised methods shape them explicitly.
4. There is a tradeoff between preserving input information and enforcing structure.
5. Representation learning connects autoencoders, CNNs, and generative modeling.

---

## Reflection Questions

1. Why is representation choice analogous to numeral systems in Goodfellow's opening example?
2. Give an example where invariance helps and one where it hurts.
3. What does disentanglement mean formally in terms of latent factors?
4. How does a softmax classifier at the top of a CNN influence learned features?
5. Why can't we call a representation 'good' without specifying a downstream task?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Hinton, G. E., et al. (1986). Distributed representations. *Cognitive Science*.
- [GLOSSARY - Representation Learning](../../GLOSSARY.md#representation-learning)
- [Chapter 14 - Autoencoders](../chapter-14-autoencoders/README.md)

---

**Next:** [Section 15.2 - Distributed Representations](./section-02-distributed-representations.md)




