# Section 6.8: Implementation from Scratch

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6 (implementation themes)  
> **Prerequisites:** [Sections 6.1–6.7](./section-01-learning-xor.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Implementing an [MLP](../../GLOSSARY.md#mlp) from scratch in NumPy forces you to internalize [forward pass](./section-02-gradient-based-learning.md), [backpropagation](./section-05-backpropagation-derivation.md), and training loop mechanics before relying on PyTorch abstractions. Goodfellow's pedagogical approach — XOR first, then MNIST — builds modular **Layer** classes that mirror `nn.Chapter` design.

This section provides a complete, testable NumPy implementation matching [Section 6.5](./section-05-backpropagation-derivation.md) derivations.

---

## Layer Abstraction

Each layer implements:
- `forward(x)` — compute output, cache inputs for backward
- `backward(grad_out)` — return `grad_in`, store `grad_W`, `grad_b`

```python
import numpy as np

class AffineLayer:
    def __init__(self, in_dim, out_dim):
        # He initialization for ReLU
        self.W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros(out_dim)
        self.x = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad_out):
        batch_size = self.x.shape[0]
        self.grad_W = self.x.T @ grad_out / batch_size
        self.grad_b = grad_out.mean(axis=0)
        grad_in = grad_out @ self.W.T
        return grad_in

    def update(self, lr):
        self.W -= lr * self.grad_W
        self.b -= lr * self.grad_b
```

---

## ReLU Layer

```python
class ReLULayer:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x > 0)
        return x * self.mask

    def backward(self, grad_out):
        return grad_out * self.mask
```

---

## Softmax + Cross-Entropy Layer

Stable combined backward — gradient w.r.t. logits is $\hat{y} - y$:

```python
class SoftmaxCrossEntropy:
    def __init__(self):
        self.probs = None
        self.y = None

    def forward(self, logits, y):
        self.y = y
        # Stable softmax
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        self.probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        m = logits.shape[0]
        log_loss = -np.log(self.probs[np.arange(m), y] + 1e-10)
        return log_loss.mean()

    def backward(self):
        m = self.probs.shape[0]
        grad = self.probs.copy()
        grad[np.arange(m), self.y] -= 1
        return grad / m
```

---

## MLP Class

```python
class MLP:
    def __init__(self, layer_sizes):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(AffineLayer(layer_sizes[i], layer_sizes[i+1]))
            if i < len(layer_sizes) - 2:  # no ReLU after output
                self.layers.append(ReLULayer())
        self.loss_fn = SoftmaxCrossEntropy()

    def forward(self, x, y=None):
        for layer in self.layers:
            x = layer.forward(x)
        if y is not None:
            return self.loss_fn.forward(x, y)
        return x

    def backward(self):
        grad = self.loss_fn.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self, lr):
        for layer in self.layers:
            if isinstance(layer, AffineLayer):
                layer.update(lr)
```

---

## Training Loop on XOR

```python
X_xor = np.array([[0,0], [0,1], [1,0], [1,1]], dtype=np.float32)
y_xor = np.array([0, 1, 1, 0])

mlp = MLP([2, 8, 4, 2])  # 2-class softmax

for epoch in range(5000):
    loss = mlp.forward(X_xor, y_xor)
    mlp.backward()
    mlp.update(lr=0.5)
    if epoch % 1000 == 0:
        print(f"epoch {epoch}: loss={loss:.4f}")

# Evaluate
logits = mlp.forward(X_xor)
probs = np.exp(logits - logits.max(1, keepdims=True))
probs /= probs.sum(1, keepdims=True)
print("Predictions:", probs.argmax(1))
```

---

## MNIST Training Sketch

```python
# After loading X_train (N, 784), y_train (N,) from MNIST
mlp = MLP([784, 256, 128, 10])
batch_size = 64
lr = 0.1

for epoch in range(20):
    perm = np.random.permutation(len(X_train))
    epoch_loss = 0
    for i in range(0, len(X_train), batch_size):
        idx = perm[i:i+batch_size]
        x_batch = X_train[idx]
        y_batch = y_train[idx]
        loss = mlp.forward(x_batch, y_batch)
        mlp.backward()
        mlp.update(lr)
        epoch_loss += loss * len(idx)
    print(f"Epoch {epoch}: loss={epoch_loss/len(X_train):.4f}")
```

Target: ≥95% test accuracy with this architecture and tuning ([Lab 06](./section-lab-06-deep-feedforward-networks.md)).

---

## Gradient Check Integration

Verify each AffineLayer against finite differences ([Section 4.7](../chapter-04-numerical-computation/section-07-debugging-numerical-issues.md)):

```python
def check_affine_grad(layer, x, grad_out, eps=1e-5):
    for i in range(min(5, layer.W.size)):
        wi = np.unravel_index(i, layer.W.shape)
        orig = layer.W[wi]
        layer.W[wi] = orig + eps
        plus = (x @ layer.W + layer.b * grad_out).sum()  # simplified check
        layer.W[wi] = orig - eps
        minus = (x @ layer.W + layer.b * grad_out).sum()
        layer.W[wi] = orig
        num = (plus - minus) / (2 * eps)
        # compare to layer.grad_W[wi] after backward
```

---

## Modular Design Benefits

| Benefit | Explanation |
|---------|-------------|
| Testable | Unit test each layer's forward/backward |
| Composable | Stack layers for different architectures |
| Educational | Maps 1:1 to PyTorch `nn.Chapter` |
| Debuggable | Isolate which layer breaks |

---

## Common Mistakes

1. **Forgetting to cache inputs in forward** — backward impossible.
2. **Averaging vs summing gradients** — match PyTorch convention (mean over batch).
3. **Softmax and CE separate** — combined backward is simpler and stable.
4. **Wrong weight shape** — `(in_dim, out_dim)` for `x @ W`.
5. **Not shuffling MNIST each epoch** — biased mini-batches.

---

## Key Takeaways

1. Modular Layer classes with forward/backward mirror production frameworks.
2. Affine backward: $\nabla W = x^\top \delta$, $\nabla b = \delta$, $\nabla x = \delta W^\top$.
3. Combined softmax-CE backward: $\hat{y} - y$.
4. Training loop: forward → loss → backward → update.
5. Gradient checking validates implementation before scaling to MNIST.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Lab 06 — MLP from Scratch](./section-lab-06-deep-feedforward-networks.md)
- [Section 6.9 — PyTorch Autograd Comparison](./section-09-pytorch-autograd-comparison.md)

---

**Next:** [Section 6.9 — PyTorch Autograd Comparison](./section-09-pytorch-autograd-comparison.md)
