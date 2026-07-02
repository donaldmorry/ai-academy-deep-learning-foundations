# Section 2.8: Pseudo-inverse and Principal Components

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.9-2.12  
> **Prerequisites:** [Section 2.7](./section-07-singular-value-decomposition.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Moore-Penrose Pseudoinverse

When $A$ is not square or not invertible, Goodfellow introduces the [pseudo-inverse](../../GLOSSARY.md#pseudo-inverse) $A^+$ using SVD:

$$
A^+ = V \Sigma^+ U^\top
$$
> **Readable form:** Pseudoinverse flips nonzero singular values and swaps U,V roles.

---


$\Sigma^+$ inverts nonzero singular values. Least-squares solution:

$$
\mathbf{x}^* = A^+ \mathbf{b}
$$
> **Readable form:** Minimum-norm least-squares solution when underdetermined.

---


## Over vs Underdetermined

- **Overdetermined** ($m > n$): typically no exact solution; $A^+\mathbf{b}$ minimizes $\|A\mathbf{x}-\mathbf{b}\|_2$.
- **Underdetermined** ($m < n$): infinitely many solutions; pseudoinverse picks minimum $\|\mathbf{x}\|_2$.

## PCA via SVD (Goodfellow Example 2.12)

1. Center data: $\tilde{X} = X - \mathbf{1}\mu^\top$
2. SVD: $\tilde{X} = U\Sigma V^\top$
3. Project: $Z = \tilde{X} V_{:,1:k} = U_{:,1:k}\Sigma_{1:k,1:k}$

```python
import numpy as np
from sklearn.datasets import load_digits
digits = load_digits()
X = digits.data.astype(float)
mu = X.mean(axis=0)
Xc = X - mu
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
k = 32
Z = Xc @ Vt[:k].T
X_recon = Z @ Vt[:k] + mu
mse = np.mean((X - X_recon)**2)
print(f"PCA k={k} reconstruction MSE: {mse:.2f}")
# Pseudoinverse least squares demo
A = np.random.randn(50, 10)
b = np.random.randn(50)
x_pinv = np.linalg.pinv(A) @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
print("pinv vs lstsq max diff:", np.max(np.abs(x_pinv - x_lstsq)))
```


## Link to Course 1

[Course 1 PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md) applied these ideas; here you see the SVD derivation Goodfellow gives in Section 2.12.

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

1. Pseudoinverse generalizes matrix inverse via SVD.
2. Least-squares solutions use A^+ when A is singular or rectangular.
3. PCA projection equals top right singular vectors of centered data.
4. Truncated reconstruction minimizes Frobenius error for fixed rank.
5. Prefer lstsq/pinv over forming (X^T X)^{-1} X^T.

---

## Reflection Questions

1. When does the pseudoinverse not exist?
2. Why center data before PCA/SVD?
3. How many parameters in rank-k PCA approximation?
4. Compare pinv to normal equations for ill-conditioned X.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 2.9-2.12. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)

---

**Previous:** [Section 2.7 - Singular Value Decomposition](./section-07-singular-value-decomposition.md)  
**Next:** [Section 2.9 - NumPy Linear Algebra](./section-09-numpy-linear-algebra.md)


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
