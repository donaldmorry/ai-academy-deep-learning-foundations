# Section 2.7: Singular Value Decomposition

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.8  
> **Prerequisites:** [Section 2.6](./section-06-eigendecomposition.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Factoring Any Matrix

Goodfellow presents the [SVD](../../GLOSSARY.md#svd) as the generalization of eigendecomposition to **rectangular** matrices. Every $A \in \mathbb{R}^{m \times n}$ factors as:

$$
A = U \Sigma V^\top
$$
> **Readable form:** A equals U times diagonal singular values Sigma times V-transpose.

---


- $U \in \mathbb{R}^{m \times m}$ orthogonal (left singular vectors)
- $\Sigma \in \mathbb{R}^{m \times n}$ diagonal with non-negative [singular values](../../GLOSSARY.md#singular-value) $\sigma_i$
- $V \in \mathbb{R}^{n \times n}$ orthogonal (right singular vectors)

## Low-Rank Approximation

Truncating to top $k$ singular values gives the best rank-$k$ approximation in Frobenius norm:

$$
A_k = U_k \Sigma_k V_k^\top
$$
> **Readable form:** Best rank-k approximation keeps top k singular triplets.

---


Used in compression, denoising, and [PCA](./section-08-pseudo-inverse-and-principal-components.md) via centered data $X$.

## Relation to PCA

For centered $X$: right singular vectors of $X$ are principal directions; $\sigma_i^2$ relates to eigenvalues of covariance.

## NumPy SVD

```python
import numpy as np
X = np.random.randn(100, 20)
Xc = X - X.mean(axis=0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
# Reconstruction with k=5
k = 5
Xk = (U[:, :k] * s[:k]) @ Vt[:k, :]
err = np.linalg.norm(Xc - Xk, 'fro') / np.linalg.norm(Xc, 'fro')
print(f"relative Frobenius error (k={k}): {err:.4f}")
print("singular values (first 8):", np.round(s[:8], 2))
```


## Conditioning

$\kappa(A) = \sigma_{\max}/\sigma_{\min}$ for full-rank square $A$. Near-zero $\sigma_{\min}$ signals rank deficiency.

## Neural Network Context

SVD analyzes weight matrices - effective rank reveals redundancy. Spectral norm $\|W\|_2 = \sigma_1$ bounds Lipschitz constant of linear layers.

## Applied Perspective (Goodfellow et al.)

The *Deep Learning* textbook treats Part I mathematics as a toolkit for implementation and debugging - not abstract algebra for its own sake. When training fails, trace back to conditioning, probability assumptions, or optimization geometry covered in these foundational sections.

---


## Study Checklist

- [ ] Reproduce the main equation from memory
- [ ] Execute and modify the NumPy code
- [ ] Identify one numerical failure mode
- [ ] Connect to Chapter 05, 06, or 07

---


## Key Takeaways

1. SVD factors any matrix into orthogonal-diagonal-orthogonal form.
2. Truncated SVD gives optimal low-rank Frobenius approximation.
3. PCA directions come from SVD of centered data.
4. Singular values measure conditioning and effective rank.
5. Spectral norm equals largest singular value.

---

## Reflection Questions

1. How does truncating SVD relate to PCA with k components?
2. Why is SVD preferred over eigendecomposition of X^T X numerically?
3. What does a rapid decay of singular values suggest about data?
4. How is spectral norm used in stability analysis?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2.8. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 2.6 - Eigendecomposition](./section-06-eigendecomposition.md)

---

**Previous:** [Section 2.6 - Eigendecomposition](./section-06-eigendecomposition.md)  
**Next:** [Section 2.8 - Pseudo-inverse and Principal Components](./section-08-pseudo-inverse-and-principal-components.md)


---

## Extended Study Notes

Re-read the corresponding section in *Deep Learning* Chapter 2. Goodfellow et al. develop these linear algebra tools as the computational language of neural networks.

### Checklist before moving on

- Can you state the main equation without looking?
- Did you run the NumPy snippet and modify one parameter?
- Can you name one numerical failure mode?
- How does this topic appear in Chapter 06 feedforward networks?

### Practice connections

Matrix operations in this chapter appear in every `nn.Linear` forward pass, every PCA projection, and every normal-equation derivation for linear regression baselines.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
