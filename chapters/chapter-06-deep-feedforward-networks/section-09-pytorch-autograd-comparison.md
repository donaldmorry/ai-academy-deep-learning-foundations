# Section 6.9: PyTorch Autograd Comparison

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6 (computational graph themes)  
> **Prerequisites:** [Section 6.8](./section-08-implementation-from-scratch.md); [Section 6.2](./section-02-gradient-based-learning.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

PyTorch's `nn.Chapter` and `autograd` implement exactly the forward/backward pattern from [Section 6.8](./section-08-implementation-from-scratch.md) — but automatically. This section verifies **numerical equivalence** between NumPy scratch code and PyTorch on identical inputs, clarifies what `loss.backward()` does, and establishes when to use framework primitives vs custom implementations.

---

## nn.Chapter Structure

```python
import torch
import torch.nn as nn

class MLP(nn.Chapter):
    def __init__(self, in_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)  # returns logits

model = MLP(784, 256, 10)
print(model)
# Shows layer hierarchy — each nn.Linear is an AffineLayer equivalent
```

`nn.Linear` stores `weight` $(\text{out}, \text{in})$ and `bias` — note PyTorch uses transposed convention vs our NumPy $(\text{in}, \text{out})$ layout.

---

## Training with Autograd

```python
import torch.optim as optim
import torch.nn.functional as F

model = MLP(784, 256, 10)
optimizer = optim.SGD(model.parameters(), lr=0.01)
# optimizer holds references to all Parameter tensors

x_batch = torch.randn(32, 784)
y_batch = torch.randint(0, 10, (32,))

optimizer.zero_grad()       # clear old gradients
logits = model(x_batch)     # forward: builds graph
loss = F.cross_entropy(logits, y_batch)  # scalar loss
loss.backward()             # reverse-mode AD: fills .grad on all params
optimizer.step()            # θ ← θ - η∇L
```

`loss.backward()` is [backpropagation](../../GLOSSARY.md#backpropagation) — one call, all gradients.

---

## Equivalence Check: NumPy vs PyTorch

```python
import torch
import torch.nn as nn
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

# PyTorch model
pt_model = nn.Sequential(
    nn.Linear(2, 4, bias=True),
    nn.ReLU(),
    nn.Linear(4, 2, bias=True),
)

# Copy weights to verify same forward pass
x_np = np.random.randn(3, 2).astype(np.float32)
x_pt = torch.tensor(x_np, requires_grad=False)

with torch.no_grad():
    pt_out = pt_model(x_pt).numpy()

# Manual numpy forward using PyTorch's weights
W1 = pt_model[0].weight.detach().numpy().T  # transpose to (in, out)
b1 = pt_model[0].bias.detach().numpy()
W2 = pt_model[2].weight.detach().numpy().T
b2 = pt_model[2].bias.detach().numpy()

h = np.maximum(0, x_np @ W1 + b1)
np_out = h @ W2 + b2

print(f"Max forward diff: {np.abs(pt_out - np_out).max():.2e}")  # ~0
```

---

## Gradient Equivalence Check

```python
x_pt = torch.tensor(x_np, requires_grad=False)
y_pt = torch.tensor([0, 1, 0])

pt_model.zero_grad()
loss = nn.functional.cross_entropy(pt_model(x_pt), y_pt)
loss.backward()

# Compare first layer weight gradient
pt_grad = pt_model[0].weight.grad.numpy()

# NumPy backprop should match (after implementing backward from Section 6.8)
print(f"PyTorch grad W1 shape: {pt_grad.shape}")
print(f"Grad norm: {np.linalg.norm(pt_grad):.4f}")
```

Run [gradient check](../chapter-04-numerical-computation/section-07-debugging-numerical-issues.md) if custom layer gradients disagree with autograd.

---

## requires_grad and Inference

```python
model.eval()  # disable dropout/batchnorm train behavior
with torch.no_grad():  # disable graph building — faster inference
    logits = model(x_test)
    preds = logits.argmax(dim=-1)
```

Training: `model.train()`, gradients enabled.  
Inference: `model.eval()`, `torch.no_grad()`.

---

## Parameter Management

```python
# All learnable parameters
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}, requires_grad={param.requires_grad}")

# Freeze layers for transfer learning
for param in model.net[0].parameters():
    param.requires_grad = False
```

Frozen parameters receive no `.grad` update.

---

## When to Use Custom vs PyTorch

| Use PyTorch | Use custom NumPy |
|-------------|------------------|
| Production training | Education / debugging |
| GPU acceleration | Algorithm papers verifying math |
| Optimized cuDNN kernels | Environments without PyTorch |
| Standard architectures | Novel layer needing grad check first |

Custom `autograd.Function` bridges both — define `forward` + `backward`, PyTorch integrates into graph.

```python
from torch.autograd import Function

class MyReLU(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).float() * x

    @staticmethod
    def backward(ctx, grad_out):
        x, = ctx.saved_tensors
        return grad_out * (x > 0).float()
```

---

## MNIST End-to-End PyTorch

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([transforms.ToTensor(), transforms.Flatten()])
train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

model = MLP(784, 256, 10)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    correct, total = 0, 0
    for x, y in train_loader:
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    print(f"Epoch {epoch}: train acc = {correct/total:.3f}")
```

Compare accuracy and loss curves to NumPy implementation — should match within optimizer and init differences.

---

## Common Mistakes

1. **Forgetting `zero_grad()`** — gradients accumulate across steps.
2. **Calling `loss.backward()` in inference** — wastes memory building graph.
3. **Weight layout confusion** — PyTorch `nn.Linear` uses $(\text{out}, \text{in})$.
4. **Not calling `model.train()`/`eval()`** — batch norm behaves wrong.
5. **Assuming autograd is magic** — it is reverse-mode AD from Section 6.5.

---

## Key Takeaways

1. `nn.Chapter.forward()` = NumPy forward; `loss.backward()` = backprop.
2. PyTorch and scratch implementations match when weights and conventions align.
3. `optimizer.zero_grad()` → forward → loss → backward → step is the training loop.
4. `torch.no_grad()` and `model.eval()` for inference.
5. Custom layers: implement backward or use `autograd.Function`; always verify with autograd.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Backpropagation](../../GLOSSARY.md#backpropagation) | [MLP](../../GLOSSARY.md#mlp)
- [Lab 06 — MLP from Scratch](./section-lab-06-deep-feedforward-networks.md)
- Course 1 — [Chapter 09: Neural Networks](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-09-neural-networks/README.md)

---

**Next:** [Lab 06 — MLP from Scratch](./section-lab-06-deep-feedforward-networks.md) | [Chapter 07 — Regularization](../chapter-07-regularization/README.md)
