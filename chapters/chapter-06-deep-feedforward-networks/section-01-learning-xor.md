# Section 6.1: Learning XOR

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6.1  
> **Prerequisites:** [Chapter 05](../chapter-05-machine-learning-basics/README.md); [Course 1, Chapter 09](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-09-neural-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

The **XOR** (exclusive or) function is the canonical demonstration that **linear models are insufficient** and **hidden layers are necessary**. Goodfellow uses XOR to introduce [feedforward networks](../../GLOSSARY.md#mlp): when exactly one of two binary inputs is 1, output 1; otherwise output 0. A single-layer perceptron cannot solve it — but a network with one hidden layer can, by learning a nonlinear feature representation.

---

## The XOR Problem

Truth table:

| $x_1$ | $x_2$ | $y$ |
|-------|-------|-----|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Training set: $\mathcal{X} = \{[0,0]^\top, [0,1]^\top, [1,0]^\top, [1,1]^\top\}$.

**Not linearly separable:** no line divides the 1-labels from 0-labels in $(x_1, x_2)$ space.

```
x2
1 | 1   0     ← (0,1)=1 and (1,1)=0 — no line separates
0 | 0   1
  +-------- x1
    0   1
```

---

## Linear Model Fails

Model $\hat{y} = \mathbf{w}^\top\mathbf{x} + b$. MSE loss:

$$
J(\mathbf{w}, b) = \frac{1}{4}\sum_{\mathbf{x} \in \mathcal{X}} (y - \hat{y})^2
$$
> **Readable form:** Loss = average squared error over four XOR points.

**Closed-form solution:** $\mathbf{w} = \mathbf{0}$, $b = 0.5$ — outputs 0.5 everywhere. Cannot fit 0 and 1 targets simultaneously.

```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
y = np.array([0, 1, 1, 0], dtype=np.float32)

# Linear model: append bias
X_b = np.column_stack([X, np.ones(4)])
w, _, _, _ = np.linalg.lstsq(X_b, y, rcond=None)
print(f"Linear weights: {w}")  # ≈ [0, 0, 0.5]
print(f"Predictions: {X_b @ w}")  # all 0.5
```

This failure motivated the original AI winter for perceptrons (Minsky & Papert, 1969) — resolved by hidden layers (Rumelhart et al., 1986).

---

## Adding a Hidden Layer

Architecture:

$$
\mathbf{h} = g(\mathbf{W}^{(1)\top}\mathbf{x} + \mathbf{c}), \quad \hat{y} = \mathbf{w}^{(2)\top}\mathbf{h} + b
$$
> **Readable form:** Hidden units = activation applied to affine transform of input; output = linear function of hidden units.

$g$ must be **nonlinear** — otherwise the composition collapses to a single linear map:

$$
f(\mathbf{x}) = \mathbf{w}^{(2)\top} g(\mathbf{W}^{(1)\top}\mathbf{x}) \quad \text{linear if } g \text{ is linear}
$$
> **Readable form:** If the hidden activation is linear, the whole two-layer network collapses into one linear function and cannot solve XOR.

Use [ReLU](../../GLOSSARY.md#relu) $g(z) = \max(0, z)$ or sigmoid.

---

## Solving XOR with 2 Hidden Units

Goodfellow's construction maps $[1,0]^\top$ and $[0,1]^\top$ to the same hidden representation, separating them from $[0,0]^\top$ and $[1,1]^\top$. In transformed space, XOR becomes linearly separable.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
    nn.Sigmoid()
)

X = torch.tensor([[0.,0.], [0.,1.], [1.,0.], [1.,1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])

optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
for epoch in range(5000):
    pred = model(X)
    loss = nn.functional.binary_cross_entropy(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Predictions:", model(X).detach().round().squeeze().tolist())
# [0, 1, 1, 0] — XOR solved!
```

---

## MSE vs Cross-Entropy for Binary XOR

Goodfellow uses MSE in the textbook derivation for mathematical simplicity. In practice, **binary cross-entropy** (Bernoulli MLE) is preferred for binary outputs — better gradients when targets are 0/1.

---

## Historical Significance

| Era | Development |
|-----|-------------|
| 1958 | Perceptron (Rosenblatt) — linear only |
| 1969 | Minsky & Papert prove perceptron cannot do XOR |
| 1986 | Backpropagation revives multilayer networks |
| Today | XOR is the "Hello World" of neural nets |

---

## Generalization Beyond XOR

XOR is tiny (4 points, no generalization concern). The section generalizes:

1. **Nonlinear problems need nonlinear models**
2. **Hidden layers create useful feature spaces**
3. **Composition of affine + nonlinear + affine solves non-separable problems**

MNIST, ImageNet, and language modeling are XOR at scale — nested nonlinear feature hierarchies.

---

## Common Mistakes

1. **Using linear activation in hidden layer** — network stays linear.
2. **Expecting single perceptron to learn XOR** — provably impossible.
3. **MSE without checking saturation** — sigmoid + MSE can have vanishing gradients; ReLU + BCE works better.
4. **Too few hidden units** — XOR needs at least 2 for some architectures.
5. **Treating XOR success as evidence of generalization** — it is a capacity proof, not a benchmark.

---

## Key Takeaways

1. XOR is not linearly separable — linear models output constant 0.5.
2. Hidden layer + nonlinear activation enables feature re-representation.
3. Without nonlinearity, depth provides no extra expressiveness.
4. Backpropagation trains the hidden layer to make XOR linearly separable in $h$-space.
5. XOR is the minimal example motivating deep feedforward networks.

---

## Geometric Construction: Hidden Space Visualization

Goodfellow's XOR solution re-represents inputs so classes become linearly separable. Inspect learned hidden activations:

```python
import torch
import torch.nn as nn
import numpy as np

model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid())
X = torch.tensor([[0.,0.], [0.,1.], [1.,0.], [1.,1.]])

# Extract hidden layer output
hidden = model[0](X)
hidden = model[1](hidden)  # after ReLU
print("Hidden representations:")
for i, x in enumerate(X):
    print(f"  input {x.tolist()} → h = {hidden[i].detach().round(decimals=2).tolist()}")

# After training, (0,1) and (1,0) should map near each other;
# (0,0) and (1,1) should map to a different region
```

The hidden layer **folds** input space — XOR becomes a linear problem in $\mathbf{h}$-space, which the output layer solves with a hyperplane.

---

## XOR Decision Boundary in Hidden Space

If hidden unit $h_1 = \text{ReLU}(x_1 + x_2 - 0.5)$ activates for exactly-one-on patterns:

$$
h_1(\mathbf{x}) = \begin{cases} x_1 + x_2 - 0.5 & x_1 + x_2 > 0.5 \\ 0 & \text{otherwise} \end{cases}
$$
> **Readable form:** This hidden unit fires when at least one input is 1 and their sum exceeds 0.5.

Combined with a second unit detecting the opposite pattern, the output layer separates the two active regions from the two inactive regions — the essence of Goodfellow's constructive proof.

---

## Reflection Questions

1. What happens if you replace ReLU with identity in the XOR network?
2. Why does MSE give a constant 0.5 prediction for linear XOR?
3. How many hidden units are minimally sufficient for XOR with ReLU?
4. How does the XOR section generalize to non-linearly-separable real-world data?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*.
- [GLOSSARY: MLP](../../GLOSSARY.md#mlp)

---

**Next:** [Section 6.2 — Gradient-Based Learning](./section-02-gradient-based-learning.md)
