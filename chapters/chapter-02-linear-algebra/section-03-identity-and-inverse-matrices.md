# Section 2.3: Identity and Inverse Matrices

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.3  
> **Prerequisites:** [Section 2.2](./section-02-matrix-multiplication.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Solving Linear Systems

Goodfellow introduces matrix inversion as the tool for analytically solving $A\mathbf{x} = \mathbf{b}$. The [neural network](../../GLOSSARY.md#neural-network) forward pass rarely inverts matrices at runtime, but understanding when inverses exist explains numerical failures in optimization and closed-form [linear regression](../../GLOSSARY.md#linear-regression).

$$
A\mathbf{x} = \mathbf{b}
$$
> **Readable form:** Matrix A times unknown vector x equals known vector b.

Each row of $A$ imposes one linear constraint on $\mathbf{x}$. When a unique solution exists, inversion provides it explicitly.

---

## The Identity Matrix

The identity $I_n \in \mathbb{R}^{n \times n}$ leaves any vector unchanged:

$$
\forall \mathbf{x} \in \mathbb{R}^n,\quad I_n \mathbf{x} = \mathbf{x}
$$
> **Readable form:** Identity times any n-vector returns that vector unchanged.

Structure: ones on the main diagonal, zeros elsewhere. Multiplying by $I_n$ is the linear-algebra analogue of multiplying a scalar by 1. Residual connections in ResNets ([Chapter 09](../chapter-09-convolutional-networks/README.md)) conceptually add a skip path that preserves identity information.

---

## Matrix Inverse

For square $A$, the inverse $A^{-1}$ satisfies:

$$
A^{-1} A = I_n
$$
> **Readable form:** Inverse of A times A equals the identity matrix.

When $A^{-1}$ exists, solving $A\mathbf{x} = \mathbf{b}$ proceeds:

$$
A\mathbf{x} = \mathbf{b} \;\Rightarrow\; A^{-1}A\mathbf{x} = A^{-1}\mathbf{b} \;\Rightarrow\; \mathbf{x} = A^{-1}\mathbf{b}
$$
> **Readable form:** Multiply both sides by A-inverse; x equals A-inverse times b.

---

## Existence Conditions

$A^{-1}$ exists if and only if:

1. $A$ is **square** ($m = n$).
2. $A$ has **full rank** - columns are linearly independent (nonsingular).

A **singular** matrix has $\det(A) = 0$ and collapses at least one direction to zero. [Section 2.4](./section-04-linear-dependence-and-span.md) develops rank, span, and linear dependence formally.

---

## Theory vs Practice

Goodfellow explicitly warns: **do not compute $A^{-1}$ in production code** when solving $A\mathbf{x} = \mathbf{b}$. Reasons:

1. **Floating-point error** accumulates in the inverse.
2. **Cost:** inversion is $O(n^3)$ but no cheaper than solve for one $\mathbf{b}$.
3. **Stability:** `np.linalg.solve` uses LU/Cholesky factorization with better conditioning.

Use [pseudo-inverse](./section-08-pseudo-inverse-and-principal-components.md) for overdetermined/underdetermined systems ($m \neq n$).

---

## Determinant and Volume

The determinant $\det(A)$ measures how $A$ scales signed volume. For $2 \times 2$:

$$
\det\begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc
$$
> **Readable form:** Determinant of 2×2 = ad minus bc.

$\det(A) = 0 \Leftrightarrow A$ is singular. Near-zero determinants signal [ill-conditioning](../chapter-04-numerical-computation/section-02-ill-conditioning.md).

---

## Connection to Normal Equations

[Ordinary least squares](../../GLOSSARY.md#ordinary-least-squares) for feature matrix $X \in \mathbb{R}^{m \times n}$:

$$
\mathbf{w}^* = (X^\top X)^{-1} X^\top \mathbf{y}
$$
> **Readable form:** Optimal weights = inverse of X-transpose X, times X-transpose y.

Requires $X^\top X$ invertible (full column rank). [Section 4.8](../chapter-04-numerical-computation/section-08-linear-least-squares.md) covers numerically stable alternatives.

---

## NumPy: Solve vs Inverse

```python
import numpy as np

np.random.seed(42)
n = 5
A = np.random.randn(n, n)
A = A @ A.T + 0.1 * np.eye(n)  # symmetric positive definite
b = np.random.randn(n)

# Preferred: solve without forming inverse
x_solve = np.linalg.solve(A, b)

# Educational: explicit inverse
A_inv = np.linalg.inv(A)
x_inv = A_inv @ b
print("max |x_solve - x_inv|:", np.max(np.abs(x_solve - x_inv)))

# Verify A^{-1} A ≈ I
print("||A^{-1}A - I||:", np.linalg.norm(A_inv @ A - np.eye(n)))

# Singular matrix
S = np.array([[1., 2.], [2., 4.]])
print("det(S):", np.linalg.det(S))
try:
    np.linalg.inv(S)
except np.linalg.LinAlgError as e:
    print("Singular:", e)
```

---

## Ill-Conditioned Example

```python
# Hilbert matrix: small eigenvalues → unstable inverse
n = 8
H = np.array([[1/(i+j+1) for j in range(n)] for i in range(n)])
print(f"cond(H): {np.linalg.cond(H):.2e}")

b1 = np.ones(n)
b2 = b1 + 1e-9 * np.random.randn(n)
x1 = np.linalg.solve(H, b1)
x2 = np.linalg.solve(H, b2)
rel = np.linalg.norm(x2 - x1) / np.linalg.norm(x1)
print(f"relative change in x from tiny b perturbation: {rel:.2e}")
```

High [condition number](../chapter-04-numerical-computation/section-02-ill-conditioning.md) means $A^{-1}$ amplifies input noise - a preview of why [gradient descent](../../GLOSSARY.md#gradient-descent) struggles on ill-conditioned loss landscapes.

---

## Summary Table

| Object | Property | DL relevance |
|--------|----------|--------------|
| $I_n$ | $I_n\mathbf{x}=\mathbf{x}$ | Skip connections; neutral transform |
| $A^{-1}$ | $A^{-1}A=I_n$ | Closed-form regression; theory |
| Singular $A$ | $\det=0$ | Non-invertible; collapsed directions |
| `linalg.solve` | Factorization-based | Preferred numerical path |

---

## Key Takeaways

1. $I_n \mathbf{x} = \mathbf{x}$; inverse satisfies $A^{-1}A = I_n$ for nonsingular square $A$.
2. Solution $\mathbf{x} = A^{-1}\mathbf{b}$ exists uniquely only when $A$ is full rank.
3. Prefer `np.linalg.solve` over `np.linalg.inv` for numerical stability.
4. Normal equations $(X^\top X)^{-1}X^\top\mathbf{y}$ link inversion to linear regression.
5. Near-singular matrices have inverses that amplify floating-point error.

---

## Reflection Questions

1. Why does Goodfellow discourage explicit matrix inversion in software?
2. What is the relationship between singular matrices and linearly dependent columns?
3. When is $(X^\top X)^{-1}$ undefined for design matrix $X$?
4. How does condition number affect trust in computed solutions?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 2.2 - Matrix Multiplication](./section-02-matrix-multiplication.md)
- [Section 2.4 - Linear Dependence and Span](./section-04-linear-dependence-and-span.md)

---

**Previous:** [Section 2.2 - Matrix Multiplication](./section-02-matrix-multiplication.md)  
**Next:** [Section 2.4 - Linear Dependence and Span](./section-04-linear-dependence-and-span.md)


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

## Extended Study Notes

Re-read the corresponding section in *Deep Learning* Chapter 2. Goodfellow et al. develop these linear algebra tools as the computational language of neural networks.

### Checklist before moving on

- Can you state the main equation without looking?
- Did you run the NumPy snippet and modify one parameter?
- Can you name one numerical failure mode?
- How does this topic appear in Chapter 06 feedforward networks?

### Practice connections

Matrix operations in this chapter appear in every `nn.Linear` forward pass, every PCA projection, and every normal-equation derivation for linear regression baselines.
