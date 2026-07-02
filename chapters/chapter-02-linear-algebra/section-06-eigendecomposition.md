# Section 2.6: Eigendecomposition

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.7  
> **Prerequisites:** [Section 2.5](./section-05-norms.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Eigenvalues and Eigenvectors

Goodfellow defines an [eigenvalue](../../GLOSSARY.md#eigenvalue) $\lambda$ and [eigenvector](../../GLOSSARY.md#eigenvector) $\mathbf{v}$ of square matrix $A$ by:

$$
A\mathbf{v} = \lambda \mathbf{v}
$$
> **Readable form:** A times v equals lambda times v - v is only scaled, not rotated.

Eigenvectors are **fixed directions** under linear transformation $A$; eigenvalues are the scale factors along those directions.

---

## Spectral Theorem (Symmetric Matrices)

For symmetric $A = A^\top$:

- All eigenvalues are **real**.
- Eigenvectors for distinct eigenvalues are **orthogonal**.

Covariance matrices in [PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md) are symmetric positive semidefinite - eigendecomposition is always well-behaved in theory.

$$
A = Q \Lambda Q^\top
$$
> **Readable form:** A equals orthogonal Q times diagonal eigenvalue matrix Lambda times Q-transpose.

$Q$ columns are orthonormal eigenvectors; $\Lambda$ diagonal holds eigenvalues.

---

## Geometric Interpretation

In the eigenbasis, $A$ scales each axis independently. If eigenvalues span many orders of magnitude, the transformation is **anisotropic** - some directions amplified, others crushed. This is the geometric root of [ill-conditioning](../chapter-04-numerical-computation/section-02-ill-conditioning.md).

---

## Connection to PCA

For centered data matrix $X$ with covariance $C = \frac{1}{m-1}X^\top X$:

- Eigenvector $\mathbf{v}_k$ with largest $\lambda_k$ = first principal component.
- Variance along direction $\mathbf{v}_k$ equals $\lambda_k$.

You saw PCA operationally in [Course 1, Chapter 06](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md); this section supplies the linear algebra foundation.

---

## Power Iteration

Iteratively multiply by $A$ and normalize - converges to dominant eigenvector:

```python
import numpy as np

np.random.seed(0)
A = np.array([[4., 1.], [2., 3.]])
v = np.random.randn(2)
for _ in range(50):
    v = A @ v
    v = v / np.linalg.norm(v)
lam = float(v @ A @ v)  # Rayleigh quotient
print("power iteration λ:", lam)
print("true max eigenvalue:", np.linalg.eigvals(A).max())
```

---

## NumPy Eigendecomposition

```python
import numpy as np

X = np.random.randn(200, 5)
Xc = X - X.mean(axis=0)
C = (Xc.T @ Xc) / (len(X) - 1)

evals, evecs = np.linalg.eigh(C)  # symmetric - use eigh
idx = np.argsort(evals)[::-1]
evals, evecs = evals[idx], evecs[:, idx]

print("eigenvalues (variances):", np.round(evals, 3))
Z = Xc @ evecs[:, :2]  # project to top-2 PCs
print("projection shape:", Z.shape)

# Verify Av = λv for first eigenpair
v0, l0 = evecs[:, 0], evals[0]
print("residual norm:", np.linalg.norm(C @ v0 - l0 * v0))
```

Always use `eigh` for symmetric matrices - faster and numerically cleaner than `eig`.

---

## Conditioning via Eigenvalues

For symmetric positive definite $A$:

$$
\kappa(A) = \frac{\lambda_{\max}}{\lambda_{\min}}
$$
> **Readable form:** Condition number = largest eigenvalue divided by smallest.

Large $\kappa$ means $A^{-1}$ amplifies noise along directions corresponding to small eigenvalues - a theme in [Chapter 04](../chapter-04-numerical-computation/README.md) and [optimization](../chapter-08-optimization/README.md).

---

## Non-Symmetric Matrices

General $A$ may have complex eigenvalues. Neural network Jacobians are typically non-symmetric; eigenvalue analysis still diagnoses stability of fixed points (vanishing/exploding dynamics in RNNs, [Chapter 10](../chapter-10-sequence-modeling/README.md)).

---

## Eigendecomposition vs SVD

For symmetric $A$, eigendecomposition and [SVD](./section-07-singular-value-decomposition.md) coincide up to sign. SVD generalizes to rectangular matrices - preferred for data matrices $X \in \mathbb{R}^{m \times n}$.

---

## Key Takeaways

1. Eigenvectors are directions preserved by $A$; eigenvalues are scale factors.
2. Symmetric matrices have real eigenvalues and orthogonal eigenvectors (spectral theorem).
3. PCA principal components are covariance eigenvectors; $\lambda_k$ is variance along PC $k$.
4. Power iteration finds the dominant eigenvector efficiently.
5. Eigenvalue spread determines matrix conditioning.

---

## Reflection Questions

1. Why use `np.linalg.eigh` instead of `eig` for covariance matrices?
2. What does a near-zero eigenvalue imply about data variance in that direction?
3. How does eigendecomposition relate to SVD for symmetric $A$?
4. When might power iteration converge slowly or fail?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 2.5 - Norms](./section-05-norms.md)
- [Course 1 - PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md)

---

**Previous:** [Section 2.5 - Norms](./section-05-norms.md)  
**Next:** [Section 2.7 - Singular Value Decomposition](./section-07-singular-value-decomposition.md)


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
