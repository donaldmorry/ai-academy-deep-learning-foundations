# Section 2.9: NumPy Linear Algebra

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2 (computational)  
> **Prerequisites:** [Section 2.8](./section-08-pseudo-inverse-and-principal-components.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## NumPy as the Reference Implementation

Goodfellow's notation maps directly to NumPy. This section consolidates **broadcasting**, `@` vs `*`, and `np.linalg` routines used throughout the course.

## Dot, At, and Broadcasting

```python
import numpy as np
# Matrix multiply
A = np.random.randn(4, 3)
B = np.random.randn(3, 5)
C = A @ B          # preferred
C2 = np.dot(A, B)  # equivalent for 2D

# Batch: (m,d) @ (d,h)
X = np.random.randn(32, 784)
W = np.random.randn(784, 128)
Z = X @ W + np.zeros((1, 128))  # bias broadcasts

# Hadamard
assert (A * A).shape == A.shape
```


## linalg Toolbox

| Function | Purpose |
|----------|---------|
| `np.linalg.solve` | Solve Ax=b |
| `np.linalg.inv` | Inverse (avoid if possible) |
| `np.linalg.svd` | SVD |
| `np.linalg.eigh` | Symmetric eigendecomposition |
| `np.linalg.pinv` | Moore-Penrose inverse |
| `np.linalg.norm` | Vector/matrix norms |

```python
import numpy as np
A = np.random.randn(5, 5)
A = A @ A.T + 0.1*np.eye(5)
b = np.ones(5)
x = np.linalg.solve(A, b)

evals, evecs = np.linalg.eigh(A)
U, s, Vt = np.linalg.svd(A)
print("eigh vs svd evals match:", np.allclose(np.sort(evals), np.sort(s)))
```


## Common Pitfalls

1. **Shape mismatch** in `@` - inner dims must align.
2. **Transposed storage** - sklearn vs PyTorch conventions differ.
3. **float32 vs float64** - conditioning worse in single precision.
4. **In-place ops** breaking autograd in PyTorch (preview [Section 6.9](../chapter-06-deep-feedforward-networks/section-09-pytorch-autograd-comparison.md)).

## Lab 02 Preview

Implement multiply, power iteration, truncated SVD, PCA - then compare to `sklearn.decomposition.PCA`.

Before trusting a library result, print the input shape, output shape, dtype, and reconstruction error. Those four checks catch most linear algebra mistakes before they propagate into a model-training bug.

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

1. Use @ for matrix multiply, * for element-wise.
2. np.linalg.solve beats inv for Ax=b.
3. eigh for symmetric; svd for general/rectangular.
4. Broadcasting applies bias across batch rows.
5. Always verify tensor shapes during debugging.

---

## Reflection Questions

1. What happens if you use * instead of @ between two matrices?
2. When is float32 risky for linear algebra?
3. Why does eigh return ordered eigenvalues for symmetric matrices?
4. How do you check reconstruction error after truncated SVD?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- NumPy Reference: numpy.org/doc/stable/reference/routines.linalg.html

---

**Previous:** [Section 2.8 - Pseudo-inverse and Principal Components](./section-08-pseudo-inverse-and-principal-components.md)  
**Next:** [Chapter 03 - Probability and Information Theory](../chapter-03-probability-information-theory/README.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
