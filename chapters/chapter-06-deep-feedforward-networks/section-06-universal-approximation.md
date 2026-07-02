# Section 6.6: Universal Approximation

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6.4 (approximation themes)  
> **Prerequisites:** [Section 6.3](./section-03-hidden-units.md); [Section 6.4](./section-04-architecture-design.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

The **[universal approximation theorem](../../GLOSSARY.md#universal-approximation)** states that a feedforward network with a single hidden layer containing enough units can approximate any continuous function on a compact domain to arbitrary accuracy — provided a nonlinear activation. Goodfellow discusses what this theorem guarantees (existence of a good representation) and what it does **not** guarantee (finding it by gradient descent, efficiency, generalization).

---

## The Theorem (Informal)

Let $f^*: \mathbb{R}^n \to \mathbb{R}$ be continuous on compact $K \subset \mathbb{R}^n$. For any $\epsilon > 0$, there exists a network with **one hidden layer**:

$$
\hat{f}(\mathbf{x}) = \sum_{j=1}^{N} v_j\, g(\mathbf{w}_j^\top \mathbf{x} + b_j)
$$
> **Readable form:** The approximating function is a weighted sum of hidden units, each applying nonlinearity $g$ to an affine projection of the input.

such that $|\hat{f}(\mathbf{x}) - f^*(\mathbf{x})| < \epsilon$ for all $\mathbf{x} \in K$.

> **Readable form:** One sufficiently wide hidden layer + nonlinear $g$ can approximate any continuous function arbitrarily well.

Classic results: Cybenko (1989) for sigmoid; Hornik et al. for broader activations including ReLU.

---

## What It Does NOT Say

| Not guaranteed | Why it matters |
|----------------|----------------|
| **Finite width suffices** | $N$ may need to be exponentially large |
| **GD finds the solution** | Optimization is separate problem |
| **Generalizes to new data** | Approximation on compact set ≠ generalization |
| **Depth unnecessary** | Depth can be exponentially more efficient |
| **Polynomial sample complexity** | May need impractical data amounts |

> **Analogy:** Universal approximation says a wrench exists in the toolbox; it doesn't say you can find it blindfolded or that it's the right tool.

---

## Depth vs Width Efficiency

Shallow wide networks can approximate but may need **exponentially many** hidden units vs polynomial for deep networks on structured functions (e.g., compositional, hierarchical).

**Example intuition:** computing parity of $n$ bits requires exponentially many units in one hidden layer but only $\mathcal{O}(n)$ units in $\mathcal{O}(\log n)$ layers.

This motivates **depth** in practice — not just universal approximation existence but **efficient** representation ([Section 6.4](./section-04-architecture-design.md)).

---

## Role of Activation Function

Theorem requires **non-polynomial** activation (sigmoid, tanh, ReLU all qualify). Polynomial activations cannot approximate non-polynomial functions regardless of width.

Linear activation: network stays linear — not universal.

---

## Demonstration: Approximating a Curve

```python
import numpy as np
import torch
import torch.nn as nn

# Target: sin(2*pi*x) on [0,1]
np.random.seed(0)
x = np.linspace(0, 1, 200).reshape(-1, 1).astype(np.float32)
y = np.sin(2 * np.pi * x)

# Single hidden layer, width 64
model = nn.Sequential(
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)

X_t = torch.tensor(x)
Y_t = torch.tensor(y)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(2000):
    pred = model(X_t)
    loss = ((pred - Y_t)**2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

final_loss = ((model(X_t) - Y_t)**2).mean().item()
print(f"Final MSE: {final_loss:.6f}")  # < 0.001 with enough units
```

Increase width → better approximation. Single layer suffices for this smooth 1D function.

---

## Approximation vs Learning

| Concept | Question |
|---------|----------|
| **Approximation** | Does $\mathcal{F}$ contain a good $f$? |
| **Optimization** | Can GD find that $f$? |
| **Generalization** | Does $f$ work on test data? |

Universal approximation addresses only the first. [Chapter 05](../chapter-05-machine-learning-basics/README.md) addresses the third via capacity and regularization.

---

## When Shallow Suffices

- Low-dimensional smooth functions
- Small datasets with simple structure
- Baseline models (single hidden layer MLP on tabular data)

When shallow fails or needs impractical width → add depth or domain-specific architecture (CNN, transformer).

---

## Common Mistakes

1. **"Universal approximation proves deep learning works"** — it proves representational capacity, not learnability.
2. **Using one neuron because theorem says wide layer** — width must be sufficient.
3. **Ignoring depth efficiency** — exponential width blowup is real.
4. **Linear network expecting universal approximation** — activation must be nonlinear.
5. **Zero training error = theorem satisfied** — may be overfitting, not approximation theory.

---

## Key Takeaways

1. One wide hidden layer can approximate any continuous function on a compact set.
2. Theorem is existence-only — does not address optimization or generalization.
3. Deep networks can represent functions exponentially more efficiently than shallow.
4. Nonlinear activation is essential; linear networks are not universal.
5. Approximation, optimization, and generalization are three separate questions.

---

## Barron's Complexity Bound (Intuition)

Barron (1993) showed that for functions with bounded **average gradient magnitude**, approximation error with $N$ hidden units scales as $\mathcal{O}(1/\sqrt{N})$ — independent of input dimension in the rate. This explains why width helps, but also why exponentially many units may still be needed for functions with large gradient variation.

> **Readable form:** More hidden units → smaller error, but rate is slow ($1/\sqrt{N}$) for worst-case smooth functions.

---

## Depth Efficiency: Parity Example

The **parity** function on $n$ bits (output 1 if odd number of 1s) requires:

- **One hidden layer:** $2^{n-1}$ hidden units (exponential)
- **$\mathcal{O}(\log n)$ hidden layers:** $\mathcal{O}(n)$ total units (polynomial)

```python
# Parity on 4 bits — truth table has 16 entries
import itertools
for bits in itertools.product([0,1], repeat=4):
    parity = sum(bits) % 2
    print(f"{bits} → {parity}")
# No single linear threshold gate can compute parity — needs composition
```

This is why depth matters for compositional structure — not just universal existence.

---

## Connection to Generalization Theory

PAC learning and VC theory provide **sample complexity** bounds: number of examples needed to generalize scales with VC dimension. A network wide enough to approximate any labeling of $m$ points has VC dimension $\Omega(m)$ — can memorize but needs regularization and more data to generalize.

Universal approximation + finite VC dimension (for bounded weights) together explain the modern practice: **overparameterize, then regularize**.

---

## Width vs Depth: Empirical Comparison

Approximate the same 1D function with shallow-wide vs deep-narrow networks:

```python
import torch
import torch.nn as nn

x = torch.linspace(-2, 2, 500).reshape(-1, 1)
y = torch.sin(x) + 0.5 * torch.sin(3 * x)

def train_and_mse(layer_sizes, epochs=3000):
    layers = []
    for i in range(len(layer_sizes) - 1):
        layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
        if i < len(layer_sizes) - 2:
            layers.append(nn.ReLU())
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x) - y)**2).mean()
        loss.backward()
        opt.step()
    return loss.item()

shallow = train_and_mse([1, 256, 1])
deep = train_and_mse([1, 32, 32, 32, 1])
print(f"Shallow-wide MSE: {shallow:.6f}")
print(f"Deep-narrow MSE:  {deep:.6f}")
```

For smooth 1D functions, shallow may suffice. For compositional or high-dimensional structure, depth achieves lower error with fewer total parameters.

---

## Reflection Questions

1. What three separate questions does universal approximation leave unanswered?
2. Why can parity not be computed by a single linear threshold unit?
3. How does Barron's bound relate hidden unit count to approximation error?
4. When is a shallow network practically sufficient despite depth efficiency theory?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems*.
- Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE TIT*.
- [GLOSSARY: Universal Approximation](../../GLOSSARY.md#universal-approximation)

---

**Next:** [Section 6.7 — Softmax and Multinomial Outputs](./section-07-softmax-and-multinomial-outputs.md)

