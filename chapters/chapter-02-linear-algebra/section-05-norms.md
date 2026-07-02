# Section 2.5: Norms

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.5  
> **Prerequisites:** [Section 2.4](./section-04-linear-dependence-and-span.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---


## Measuring Size in Vector Spaces

Goodfellow defines a **norm** as a function mapping vectors to non-negative scalars that measures "size." [Norms](../../GLOSSARY.md#norm) underpin [regularization](../chapter-07-regularization/section-02-l2-and-l1-weight-decay.md), [gradient clipping](../chapter-04-numerical-computation/section-03-gradient-based-optimization.md), and distance metrics in embedding spaces.

A norm $\|\cdot\|$ must satisfy: positivity, homogeneity $\|c\mathbf{x}\| = |c|\|\mathbf{x}\|$, and the triangle inequality.

$$
\|\mathbf{x}\|_p = \left(\sum_i |x_i|^p\right)^{1/p}
$$
> **Readable form:** Lp norm = p-th root of sum of |xi|^p.

---


## L2 (Euclidean) Norm

$$
\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}
$$
> **Readable form:** L2 norm = square root of sum of squared components.

---


The L2 norm is the straight-line distance from the origin. [Weight decay](../chapter-07-regularization/section-02-l2-and-l1-weight-decay.md) penalizes $\|\mathbf{w}\|_2^2$. [Gradient descent](../../GLOSSARY.md#gradient-descent) step sizes often scale relative to gradient L2 norm.

## L1 (Manhattan) Norm

$$
\|\mathbf{x}\|_1 = \sum_i |x_i|
$$
> **Readable form:** L1 norm = sum of absolute values.

---


L1 encourages sparsity in [Lasso](../../GLOSSARY.md#regularization) - many weights driven exactly to zero. Robust to outliers compared to L2 in some loss contexts.

## L∞ (Max) Norm

$$
\|\mathbf{x}\|_\infty = \max_i |x_i|
$$
> **Readable form:** L-infinity = largest absolute component.

---


Used in adversarial perturbation budgets ($\ell_\infty$ attacks) and analyzing worst-case activation magnitudes.

## Frobenius Norm (Matrices)

$$
\|A\|_F = \sqrt{\sum_{i,j} A_{i,j}^2}
$$
> **Readable form:** Frobenius norm = sqrt of sum of all squared entries.

---


Treats a matrix as a long vector. Appears in weight initialization analysis and [SVD](../../GLOSSARY.md#svd) truncation - keeping top singular values minimizes Frobenius error for fixed rank.

## Norms and Regularization

| Norm | Penalty | Effect on weights |
|------|---------|-------------------|
| L2 | $\lambda\|\mathbf{w}\|_2^2$ | Small, diffuse weights |
| L1 | $\lambda\|\mathbf{w}\|_1$ | Sparse weights |
| Frobenius | $\lambda\|W\|_F^2$ | Matrix weight decay |

## NumPy Norms

```python
import numpy as np

x = np.array([3., -4., 0.])
print("L2:", np.linalg.norm(x, ord=2))
print("L1:", np.linalg.norm(x, ord=1))
print("Linf:", np.linalg.norm(x, ord=np.inf))

W = np.random.randn(4, 6)
print("Frobenius:", np.linalg.norm(W, 'fro'))

# Unit vector
u = x / np.linalg.norm(x)
print("||u||_2:", np.linalg.norm(u))

# L2 ball visualization data: random directions, scale to boundary
rng = np.random.default_rng(0)
dirs = rng.normal(size=(1000, 2))
dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
print("all on unit circle:", np.allclose(np.linalg.norm(dirs, axis=1), 1.0))
```


## Operator Norm (Preview)

The spectral norm $\|A\|_2 = \max_{\|\mathbf{x}\|=1} \|A\mathbf{x}\|_2$ equals the largest singular value $\sigma_1$. Controls Lipschitz constant of linear layers - important for [stable training](../chapter-04-numerical-computation/README.md).

## Cosine Similarity and Angles

$$
\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2}
$$
> **Readable form:** Cosine = dot product divided by product of L2 norms.

---


Used in [embedding similarity](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-04-text-classification/section-07-cosine-similarity-and-recommender-systems.md). Invariant to vector length - only direction matters.

## Distance from Norms

$d(\mathbf{x}, \mathbf{y}) = \|\mathbf{x} - \mathbf{y}\|_p$ defines metric structure. L2 distance in feature space drives [k-NN](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/section-05-supervised-learning-k-nearest-neighbors.md); L1 is more robust in high dimensions for some retrieval tasks.

## Goodfellow's Perspective

Goodfellow, Bengio, and Courville present this material as **applied** mathematics - proofs are secondary to computational interpretation. Every concept here appears later in gradient computation, probabilistic losses, or architectural design. Revisit this section when those connections surface in training code.

---


## Bridge to Practice

When implementing in NumPy or PyTorch, always verify **shapes** with `tensor.shape` and test on toy data before scaling to full datasets. Numerical issues often appear only at batch scale or with ill-conditioned weight initialization.

---


## Study Checklist

- [ ] Can you state the main equation from memory?
- [ ] Can you implement the NumPy snippet without looking?
- [ ] Can you explain when this concept fails numerically?
- [ ] Can you link this to one later chapter (06, 07, or 08)?

---


## Key Takeaways

1. Norms measure vector/matrix size; L2, L1, L∞, and Frobenius dominate deep learning.
2. L2 weight decay penalizes $\|\mathbf{w}\|_2^2$; L1 encourages sparsity.
3. Frobenius norm treats matrices as flat vectors for regularization and SVD.
4. Spectral norm (largest singular value) bounds linear layer gain.
5. Cosine similarity uses L2 norms to measure angle between vectors.

---

## Reflection Questions

1. Why does L2 regularization shrink weights toward zero but rarely to exactly zero?
2. How does the Frobenius norm relate to the trace of $A^\top A$?
3. When would you prefer L1 over L2 penalty on weights?
4. What is the L2 norm of a one-hot vector in $\mathbb{R}^K$?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 2.4 - Linear Dependence and Span](./section-04-linear-dependence-and-span.md)
- [Chapter 07 - Regularization](../chapter-07-regularization/README.md)

---

**Previous:** [Section 2.4 - Linear Dependence and Span](./section-04-linear-dependence-and-span.md)  
**Next:** [Section 2.6 - Eigendecomposition](./section-06-eigendecomposition.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
