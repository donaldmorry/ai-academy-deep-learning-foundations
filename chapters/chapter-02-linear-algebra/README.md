# Chapter 02: Linear Algebra for Machine Learning

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 2
> **Part:** Part I: Applied Math and Machine Learning Basics
> **Estimated time:** 12–15 hours
> **Prerequisites:** [Chapter 01 — Introduction](../chapter-01-introduction/README.md); [Course 1 — Chapter 06: PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md)

---

## Chapter Overview

Linear algebra is the language of deep learning. Every forward pass is matrix multiplication; every optimization step operates in vector spaces. This chapter covers scalars, vectors, matrices, norms, eigendecomposition, SVD, and pseudo-inverse — with emphasis on computational interpretation rather than abstract proofs. You will connect these tools to PCA (Course 1) and the weight matrices you train in later chapters.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Perform vector and matrix operations used in neural network implementations
2. Interpret norms, dot products, and angles in high-dimensional spaces
3. Compute and interpret eigenvalues and eigenvectors of symmetric matrices
4. Apply SVD for dimensionality reduction and low-rank approximation
5. Use the Moore-Penrose pseudo-inverse for underdetermined linear systems
6. Connect matrix calculus prerequisites to gradient-based learning
7. Implement core operations in NumPy with correct broadcasting semantics

---

## Sections

| # | Section | Status | Topics |
|---|--------|--------|--------|
| 2.1 | [Scalars, Vectors, Matrices, Tensors](./section-01-scalars-vectors-matrices-and-tensors.md) | ✅ | Notation; indexing; transpose; basic operations |
| 2.2 | [Matrix Multiplication](./section-02-matrix-multiplication.md) | ✅ | Dot products; batch matrix multiply; computational cost |
| 2.3 | [Identity and Inverse Matrices](./section-03-identity-and-inverse-matrices.md) | ✅ | Linear systems; invertibility; numerical stability |
| 2.4 | [Linear Dependence and Span](./section-04-linear-dependence-and-span.md) | ✅ | Rank; basis; dimensionality; rank deficiency |
| 2.5 | [Norms](./section-05-norms.md) | ✅ | L1, L2, Frobenius, max norms; regularization connection |
| 2.6 | [Eigendecomposition](./section-06-eigendecomposition.md) | ✅ | Eigenvalues; eigenvectors; spectral theorem; PCA link |
| 2.7 | [Singular Value Decomposition](./section-07-singular-value-decomposition.md) | ✅ | SVD factors; truncation; relation to PCA |
| 2.8 | [Pseudo-inverse and Principal Components](./section-08-pseudo-inverse-and-principal-components.md) | ✅ | Moore-Penrose inverse; PCA via SVD |
| 2.9 | [NumPy Linear Algebra](./section-09-numpy-linear-algebra.md) | ✅ | np.dot, @, linalg.svd, broadcasting pitfalls |

---

## Lab / Project

**Lab 02: Linear Algebra Toolkit**

Implement from scratch (NumPy only): matrix multiply, L2 norm, power iteration for dominant eigenvector, truncated SVD reconstruction, and PCA on MNIST digits. Compare your PCA projection to sklearn.decomposition.PCA. Report reconstruction error vs. number of components.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| PCA dimensionality reduction | Course 1, Chapter 06 — applied PCA before SVD theory |
| Math appendix | Course 2, Appendix A — formal linear algebra reference |
| Weight matrices in neural nets | Course 3, Chapter 06 — feedforward layers |

---

## Prerequisites

- [Chapter 01 — Introduction](../chapter-01-introduction/README.md)
- [Course 1 — Chapter 06: PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md)

---

## Self-Assessment

1. Why is matrix multiplication non-commutative, and why does that matter for neural nets?
2. How does SVD relate to PCA for centered data?
3. What does a near-zero eigenvalue indicate about a covariance matrix?
4. When is the pseudo-inverse preferred over the standard inverse?
5. What is the computational complexity of multiplying two n×n matrices?
6. How does broadcasting in NumPy simplify batch operations?

---

**Previous:** [Chapter 01 — Introduction to Deep Learning](../chapter-01-introduction/README.md)
**Next:** [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md)
