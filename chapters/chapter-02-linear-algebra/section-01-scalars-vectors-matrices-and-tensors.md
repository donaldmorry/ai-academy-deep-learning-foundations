# Section 2.1: Scalars, Vectors, Matrices, and Tensors

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.1  
> **Prerequisites:** [Chapter 01 - Introduction](../chapter-01-introduction/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Why Linear Algebra First

Goodfellow et al. open Part I with linear algebra because **every forward pass in a neural network is linear algebra** - matrix multiplies, vector additions, broadcasting - wrapped in nonlinear activations. If you've done PCA in [Course 1, Chapter 06](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md), you've already used eigenvectors without the full vocabulary. This section names the objects.

> **Readable form:** Scalars are single numbers; vectors are ordered lists; matrices are 2-D grids; tensors generalize to any number of axes. Deep learning lives in $\mathbb{R}^n$ and its tensor products.

---

## Scalars

A **scalar** is a single number, written in italics: $s \in \mathbb{R}$ or $n \in \mathbb{N}$.

$$
\alpha = 3.14, \quad \lambda = -0.01
$$
> **Readable form:** Learning rate $\lambda$ and scale $\alpha$ are scalars - one number each, no index.

In NumPy, a 0-D `array` or Python `float` behaves as a scalar. Gradients of scalar [losses](../../GLOSSARY.md#mse) drive [gradient descent](../../GLOSSARY.md#gradient-descent).

---

## Vectors

A **vector** $\mathbf{x} \in \mathbb{R}^n$ is an ordered $n$-tuple, typically a **column**:

$$
\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}
$$
> **Readable form:** Vector x stacks n numbers; $x_i$ is the i-th entry.

Goodfellow uses bold lowercase for vectors. A **mini-batch** of $m$ examples is often stored as $X \in \mathbb{R}^{m \times n}$ - each **row** is one example, each **column** one feature (convention varies; always check the code).

**Indexing sets:** $S = \{1,3,6\}$ gives subvector $\mathbf{x}_S$; $\mathbf{x}_{-i}$ excludes index $i$.

---

## Matrices

A matrix $A \in \mathbb{R}^{m \times n}$ has $m$ rows and $n$ columns. Entry $A_{i,j}$ is row $i$, column $j$.

$$
A_{i,:} = \text{row } i, \quad A_{:,j} = \text{column } j
$$
> **Readable form:** Comma-colon notation picks whole rows or columns.

Weight matrix $W^{(l)}$ in layer $l$ maps inputs to pre-activations:

$$
\mathbf{z}^{(l)} = W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}
$$
> **Readable form:** Pre-activation z equals weight matrix times previous hidden state plus bias.

---

## Tensors

A **tensor** generalizes to $k$ axes. An image batch might be $X \in \mathbb{R}^{N \times H \times W \times C}$ (batch, height, width, channels).

| Rank | Name | Deep learning example |
|------|------|----------------------|
| 0 | Scalar | Loss value $L$ |
| 1 | Vector | Bias $\mathbf{b}$, logits |
| 2 | Matrix | Weight layer $W$ |
| 3+ | Tensor | Image batch, conv feature maps |

> **Readable form:** Rank-0 = scalar, rank-1 = vector, rank-2 = matrix, rank-3+ = tensor.

Convolutional networks ([Chapter 09](../chapter-09-convolutional-networks/README.md)) are tensor programs; feedforward nets ([Chapter 06](../chapter-06-deep-feedforward-networks/README.md)) mostly use rank-2 matrices.

---

## Transpose

The transpose $A^\top$ reflects $A$ across the main diagonal:

$$
(A^\top)_{i,j} = A_{j,i}
$$
> **Readable form:** The transpose swaps matrix rows and columns, so entry $(i,j)$ becomes entry $(j,i)$.

A column vector $\mathbf{x}$ has transpose $\mathbf{x}^\top$ - a row vector. A scalar is its own transpose: $a = a^\top$.

```python
import numpy as np

A = np.array([[1, 2, 3],
              [4, 5, 6]])  # 2x3
print(A.T.shape)  # (3, 2)
print(A.T)
# [[1 4]
#  [2 5]
#  [3 6]]
```

---

## Broadcasting

Deep-learning **broadcasting** adds vector $\mathbf{b}$ to each row of $A$ without explicit replication:

$$
C = A + \mathbf{b} \quad \Leftrightarrow \quad C_{i,j} = A_{i,j} + b_j
$$
> **Readable form:** Same bias added to every row - NumPy expands b implicitly along rows.

This is how a single bias vector pairs with a batch matrix in one expression.

```python
import numpy as np

X = np.array([[1., 2., 3.],
              [4., 5., 6.]])  # 2 examples, 3 features
b = np.array([10., 20., 30.])   # bias per feature
print(X + b)
# [[11. 22. 33.]
#  [14. 25. 36.]]

# Shape discipline: (m,n) + (n,) works; (m,n) + (m,) needs care
row_bias = np.array([100., 200.]).reshape(-1, 1)  # column for row-wise
print(X + row_bias)
```

**Pitfall:** Silent wrong shapes can broadcast incorrectly in NumPy 1.x; prefer explicit `reshape` when learning.

---

## Element-wise vs Matrix Operations

**Hadamard** (element-wise) product:

$$
(A \odot B)_{i,j} = A_{i,j} B_{i,j}
$$
> **Readable form:** The Hadamard product multiplies two matrices element by element at matching positions.

Used in gates (LSTM) and attention masks. **Matrix product** $AB$ is **not** element-wise; inner dimensions must align ([Section 2.2](./section-02-matrix-multiplication.md)).

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A * B)      # Hadamard: [[5,12],[21,32]]
print(A @ B)      # Matrix: [[19,22],[43,50]]
```

---

## Notation Cheat Sheet

| Object | Symbol | Shape example |
|--------|--------|---------------|
| Scalar | $a$ | - |
| Vector | $\mathbf{x}$ | $(n,)$ or $(n,1)$ |
| Matrix | $W$ | $(d_\text{out}, d_\text{in})$ |
| Tensor | $\mathcal{X}$ | $(N, H, W, C)$ |

Goodfellow's weight matrix for $\mathbf{z} = W\mathbf{h}$ often uses $W$ with shape matching $(d_\text{out}, d_\text{in})$ so that columns of $W$ are filters on $\mathbf{h}$. PyTorch `nn.Linear(in, out)` stores $W^\top$ internally - always read the docs.

---

## Connection to Neural Networks

One dense layer:

H = \sigma(X W^\top + \mathbf{b})
$$

with $X \in \mathbb{R}^{m \times d}$, $W \in \mathbb{R}^{h \times d}$, $\mathbf{b} \in \mathbb{R}^{h}$.

$$
> **Readable form:** m examples flow through the same weights; broadcasting applies bias to every row.

The **representation** $H$ is a matrix - each row a learned feature vector for one example. Stacking layers builds a hierarchy ([Section 1.1](../chapter-01-introduction/section-01-what-is-deep-learning.md)).

---

## Key Takeaways

1. Scalars, vectors, matrices, and tensors are the typed objects of deep learning.
2. Transpose and broadcasting conventions match NumPy and PyTorch.
3. Mini-batches are matrices; image batches are higher-rank tensors.
4. Distinguish Hadamard (`*`) vs matrix multiply (`@`) - a common bug source.
5. Always verify weight matrix orientation against your framework.

---

## Reflection Questions

1. If $A$ is $4 \times 3$ and $\mathbf{x}$ is length 3, what is the shape of $A\mathbf{x}$?
2. Why does Goodfellow allow $A + \mathbf{b}$ without explicit replication of $\mathbf{b}$?
3. What rank is a grayscale image? A color image batch of 64 images?
4. How does tensor rank relate to `ndim` in NumPy?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2.1. MIT Press. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Shilov, G. E. (1977). *Linear Algebra*. Dover.
- [Course 1 - PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md)

---

**Next:** [Section 2.2 - Matrix Multiplication](./section-02-matrix-multiplication.md)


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
