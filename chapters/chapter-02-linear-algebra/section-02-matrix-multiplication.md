# Section 2.2: Matrix Multiplication

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 2.2  
> **Prerequisites:** [Section 2.1](./section-01-scalars-vectors-matrices-and-tensors.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Workhorse of Deep Learning

Every [neural network](../../GLOSSARY.md#neural-network) layer applies a weight matrix to an input matrix. Goodfellow et al. emphasize that **matrix multiplication** - not element-wise product - is the operation that mixes features across dimensions. Confusing `@` with `*` is one of the most common bugs in student implementations.

---

## Definition

The matrix product $C = AB$ is defined when $A$ has shape $m \times n$ and $B$ has shape $n \times p$:

$$
C_{i,j} = \sum_{k=1}^{n} A_{i,k} B_{k,j}
$$
> **Readable form:** Entry (i,j) of C equals the dot product of row i of A with column j of B.

The result $C$ has shape $m \times p$. The inner dimension $n$ must match - this is the "contracted" axis.

---

## Dot Product as a Special Case

For column vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$:

$$
\mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{n} x_i y_i
$$
> **Readable form:** Dot product sums element-wise products - yields a scalar.

The dot product is **commutative**: $\mathbf{x}^\top \mathbf{y} = \mathbf{y}^\top \mathbf{x}$. Matrix multiplication is **not** commutative in general.

---

## Row-Column Interpretation

Goodfellow suggests viewing $C = AB$ as:

- Each entry $C_{i,j}$ = dot product of **row** $i$ of $A$ with **column** $j$ of $B$.
- Each **row** of $C$ = row $i$ of $A$ multiplied by the full matrix $B$.
- Each **column** of $C$ = full matrix $A$ multiplied by column $j$ of $B$.

In deep learning, a mini-batch $X \in \mathbb{R}^{m \times d}$ stores $m$ examples as rows. The linear map $Z = XW$ produces $m$ output vectors in parallel.

---

## Algebraic Properties

Properties used constantly in [backpropagation](../../GLOSSARY.md#backpropagation):

$$
A(B + C) = AB + AC \quad \text{(distributive)}
$$
> **Readable form:** Matrix multiply distributes over addition.

$$
A(BC) = (AB)C \quad \text{(associative)}
$$
> **Readable form:** Parentheses can be regrouped freely.

$$
(AB)^\top = B^\top A^\top
$$
> **Readable form:** Transpose reverses multiplication order - essential for gradient shapes.

These identities let us rearrange gradient expressions without recomputing from scratch.

---

## Hadamard (Element-wise) Product

$$
(A \odot B)_{i,j} = A_{i,j} \cdot B_{i,j}
$$
> **Readable form:** Hadamard product multiplies matching entries - shapes must be identical.

Goodfellow distinguishes this from the standard matrix product. [ReLU](../../GLOSSARY.md#relu) activations, dropout masks, and gating mechanisms use Hadamard product (`*` in NumPy), not `@`.

---

## Linear Systems

A system of $m$ equations in $n$ unknowns compacts to:

$$
A\mathbf{x} = \mathbf{b}
$$
> **Readable form:** Matrix A times unknown vector x equals known vector b.

Each row $A_{i,:}\mathbf{x} = b_i$ is one scalar constraint. A neural layer $\mathbf{z} = W\mathbf{h} + \mathbf{b}$ is the batched analogue: each row of $Z$ is one example's pre-activation vector.

Explicit expansion for one row:

$$
\sum_{j=1}^{n} A_{i,j} x_j = b_i
$$
> **Readable form:** Row i of A dotted with x equals entry i of b.

---

## Computational Cost

Multiplying $(m \times n)(n \times p)$ requires $2mnp$ floating-point operations (multiply-adds). For square $n \times n$ matrices: $O(n^3)$.

| Operation | Shapes | Output | DL context |
|-----------|--------|--------|------------|
| $XW$ | $(m,d)(d,h)$ | $(m,h)$ | Batch linear layer |
| $\delta W^\top$ | $(m,h)(h,d)$ | $(m,d)$ | Backprop to input |
| $X^\top \delta$ | $(d,m)(m,h)$ | $(d,h)$ | Weight gradient |

GPUs accelerate these via cuBLAS and tensor cores. Python triple loops are for pedagogy only.

---

## NumPy: Batch Matrix Multiply

```python
import numpy as np

np.random.seed(0)
m, d_in, d_out = 32, 784, 128  # mini-batch MNIST-style

X = np.random.randn(m, d_in) * 0.01
W = np.random.randn(d_in, d_out) * np.sqrt(2.0 / d_in)
b = np.zeros((1, d_out))

# Forward: Z[i,j] = dot(X[i,:], W[:,j]) + b[j]
Z = X @ W + b
assert Z.shape == (m, d_out)

# Verify one entry manually
i, j = 3, 7
manual = np.dot(X[i, :], W[:, j]) + b[0, j]
assert np.isclose(Z[i, j], manual)

# Hadamard: dropout mask after ReLU
H = np.maximum(0, Z)
mask = (np.random.rand(*H.shape) > 0.5).astype(float)
H_dropped = H * mask  # element-wise, NOT @

print(f"Z shape: {Z.shape}")
print(f"Approx FLOPs: {2 * m * d_in * d_out:,}")
```

---

## Two-Layer Forward Pass

```python
def mlp_forward(X, W1, b1, W2, b2):
    """X: (m, d). Returns logits (m, c)."""
    H = np.maximum(0, X @ W1 + b1)   # hidden ReLU
    return H @ W2 + b2                  # output logits

m, d, h, c = 8, 4, 6, 3
X = np.random.randn(m, d)
W1 = np.random.randn(d, h) * 0.1
W2 = np.random.randn(h, c) * 0.1
logits = mlp_forward(X, W1, np.zeros((1, h)), W2, np.zeros((1, c)))
print(f"Logits shape: {logits.shape}")  # (8, 3)
```

Each `@` is one layer's linear transform. Nonlinearities sit **between** matrix multiplies.

---

## Connection to Feedforward Networks

A depth-$L$ network composes:

$$
\mathbf{h}^{(l)} = \sigma\!\left(W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right)
$$
> **Readable form:** Layer l hidden state = activation of (weights times previous hidden state plus bias).

[Chapter 06](../chapter-06-deep-feedforward-networks/README.md) builds exactly this. Shape literacy here prevents silent broadcasting bugs during training.

---

## Transpose and Backprop Preview

If $L = \|\mathbf{y} - XW\|_F^2$, the gradient w.r.t. $W$ involves $X^\top \delta$. The transpose rule $(AB)^\top = B^\top A^\top$ explains why weight gradients have shape matching $W$ while activation gradients flow backward through $W^\top$.

---

## Common Pitfalls

1. **Transposed weights:** Frameworks differ on whether `nn.Linear` stores $W$ or $W^\top$ - always check `.weight.shape`.
2. **Column vs row batches:** Textbooks use column vectors; NumPy/PyTorch default to row examples.
3. **Broadcasting bias:** $\mathbf{b} \in \mathbb{R}^{1 \times h}$ broadcasts across $m$ rows - verify with `assert`.
4. **3-D batched matmul:** Attention uses `(..., n, m) @ (..., m, p)` - know your leading dimensions.

---

## Geometric Intuition

Each column of $W$ specifies a direction in input space. The output $XW$ measures how much each example aligns with each direction - a learned feature projection. Stacking layers composes these projections with nonlinear reparameterizations, building hierarchical features ([Section 1.1](../chapter-01-introduction/section-01-what-is-deep-learning.md)).

---

## Key Takeaways

1. Matrix product $C_{i,j}$ is the dot product of row $i$ of $A$ with column $j$ of $B$; inner dimensions must match.
2. Distributive, associative, and transpose identities underpin [backpropagation](../../GLOSSARY.md#backpropagation).
3. $AB \neq BA$ in general - layer order matters.
4. Batch forward passes are $Z = XW + \mathbf{b}$; activations use element-wise ops.
5. Complexity $O(mnp)$ drives GPU kernel design for large models.

---

## Reflection Questions

1. If $W \in \mathbb{R}^{d \times h}$, must $X$ be $(m, d)$ or $(d, m)$ for $XW$ to yield $(m, h)$?
2. Why is $(AB)^\top = B^\top A^\top$ essential when deriving $\partial L / \partial W$?
3. Estimate FLOPs for one forward pass through $784 \to 512 \to 10$ with batch size 128.
4. When does element-wise product appear in dropout or gating?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2.2. MIT Press. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge.
- [Section 2.1 - Scalars, Vectors, Matrices, Tensors](./section-01-scalars-vectors-matrices-and-tensors.md)

---

**Previous:** [Section 2.1 - Scalars, Vectors, Matrices, Tensors](./section-01-scalars-vectors-matrices-and-tensors.md)  
**Next:** [Section 2.3 - Identity and Inverse Matrices](./section-03-identity-and-inverse-matrices.md)



