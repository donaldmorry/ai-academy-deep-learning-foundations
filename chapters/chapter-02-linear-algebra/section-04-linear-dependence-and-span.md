# Section 2.4: Linear Dependence and Span

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.4  
> **Prerequisites:** [Section 2.3](./section-03-identity-and-inverse-matrices.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Columns as Directions

Goodfellow offers a geometric picture: columns of $A$ are directions from the origin. Solving $A\mathbf{x} = \mathbf{b}$ asks whether $\mathbf{b}$ can be reached by scaling and summing those directions.

$$
A\mathbf{x} = \sum_i x_i A_{:,i}
$$
> **Readable form:** A times x equals a weighted sum of columns of A - a linear combination.

The set of all reachable points is the **column space** (range) of $A$.

---

## Linear Combinations and Span

Given vectors $\{\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(k)}\}$:

$$
\sum_{i=1}^{k} c_i \mathbf{v}^{(i)}
$$
> **Readable form:** Linear combination = scalar weights times each vector, summed.

The **span** is the set of all such combinations. If $\mathbf{b} \notin \text{span}\{A_{:,i}\}$, then $A\mathbf{x}=\mathbf{b}$ has **no** solution.

---

## Linear Independence

Vectors are **linearly independent** if no vector is a combination of the others. Equivalently:

$$
\sum_i c_i \mathbf{v}^{(i)} = \mathbf{0} \;\Rightarrow\; c_i = 0 \;\forall i
$$
> **Readable form:** Only the trivial all-zero weighting produces the zero vector.

**Linearly dependent** columns mean redundancy - two columns pointing the same way waste a degree of freedom. Duplicate features in a dataset create rank deficiency.

---

## Rank and Dimension

**Rank** = number of linearly independent columns (equals independent rows for any matrix). For $A \in \mathbb{R}^{m \times n}$:

- $\text{rank}(A) \leq \min(m, n)$.
- Full column rank: $\text{rank} = n$ (requires $m \geq n$ for $A\mathbf{x}=\mathbf{b}$ to have solutions for all $\mathbf{b}$).
- Full row rank: $\text{rank} = m$.

In deep learning, rank deficiency in weight matrices can limit representational capacity of a layer.

---

## Square Invertible Matrices

For $A \in \mathbb{R}^{n \times n}$, invertibility requires:

1. $\text{rank}(A) = n$ (all columns independent).
2. Column space = all of $\mathbb{R}^n$.

Otherwise $A$ is **singular** - [Section 2.3](./section-03-identity-and-inverse-matrices.md). Underdetermined systems ($n > m$) have infinitely many solutions when consistent; overdetermined ($n < m$) may have none.

---

## Underdetermined Systems and Null Space

If $A\mathbf{x} = \mathbf{b}$ has a solution and $\text{nullity}(A) > 0$, infinitely many solutions exist:

$$
\mathbf{x} = \mathbf{x}_0 + \sum_j \alpha_j \mathbf{n}_j
$$
> **Readable form:** General solution = one particular solution plus any combination of null-space vectors.

The **null space** contains directions $A$ maps to zero. [Weight decay](../chapter-07-regularization/section-02-l2-and-l1-weight-decay.md) picks among equivalent solutions.

---

## Connection to Neural Network Layers

A layer $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ maps to at most a $d_{\text{out}}$-dimensional subspace of activations. If $d_{\text{out}} < d_{\text{in}}$ with full rank, the layer compresses information (bottleneck). If columns of $W$ are dependent, effective width is smaller than $d_{\text{out}}$.

---

## NumPy: Rank and Independence

```python
import numpy as np

# Full rank 3x3
A = np.random.randn(3, 3)
print("rank(A):", np.linalg.matrix_rank(A))

# Dependent columns: col2 = 2 * col1
B = np.array([[1., 2., 1.],
              [0., 0., 1.],
              [1., 2., 0.]])
print("rank(B):", np.linalg.matrix_rank(B))  # 2, not 3

# Check if b is in column space (consistent system)
b = np.array([3., 1., 2.])
Ab = np.column_stack([B, b])
print("augmented rank:", np.linalg.matrix_rank(Ab))
print("consistent:", np.linalg.matrix_rank(Ab) == np.linalg.matrix_rank(B))

# Null space via SVD (preview Section 2.7)
U, s, Vt = np.linalg.svd(B)
tol = 1e-10
null_mask = s < tol
if null_mask.any():
    null_space = Vt[null_mask].T
    print("null space basis shape:", null_space.shape)
    print("B @ null:", B @ null_space[:, 0])  # ~0
```

---

## Span in Feature Space

```python
# Two independent 2-D directions span R^2
v1 = np.array([1., 0.])
v2 = np.array([0., 1.])
b = np.array([2.5, -1.3])
# Solve c1*v1 + c2*v2 = b
c = np.linalg.solve(np.column_stack([v1, v2]), b)
print("coefficients:", c)

# Dependent: only span a line
w1 = np.array([1., 2.])
w2 = np.array([2., 4.])
M = np.column_stack([w1, w2])
print("rank:", np.linalg.matrix_rank(M))  # 1
```

---

## Rank and Data Matrices

For centered data matrix $X \in \mathbb{R}^{m \times d}$ with $m$ examples and $d$ features:

- $\text{rank}(X) \leq \min(m, d)$.
- If $m < d$, at most $m$ independent directions - curse of dimensionality preview ([Chapter 05](../chapter-05-machine-learning-basics/README.md)).

[PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md) uses eigendecomposition of $X^\top X$, whose rank equals $\text{rank}(X)$.

---

## Key Takeaways

1. $A\mathbf{x}$ is a linear combination of columns of $A$; solutions exist iff $\mathbf{b}$ lies in the column space.
2. Linear independence means no redundant columns; rank counts independent directions.
3. Square invertible matrices require full rank $n$.
4. Null space directions yield infinitely many solutions when underdetermined.
5. Effective layer width is limited by rank of weight matrices.

---

## Reflection Questions

1. Why do duplicate features reduce the rank of a design matrix?
2. If $A$ is $3 \times 2$ with rank 2, can every $\mathbf{b} \in \mathbb{R}^3$ be reached?
3. How does rank deficiency relate to non-unique least-squares solutions?
4. What is the maximum rank of a $100 \times 50$ data matrix?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 2.3 - Identity and Inverse Matrices](./section-03-identity-and-inverse-matrices.md)
- [Section 2.5 - Norms](./section-05-norms.md)

---

**Previous:** [Section 2.3 - Identity and Inverse Matrices](./section-03-identity-and-inverse-matrices.md)  
**Next:** [Section 2.5 - Norms](./section-05-norms.md)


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
