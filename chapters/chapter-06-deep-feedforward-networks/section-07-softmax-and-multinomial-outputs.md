# Section 6.7: Softmax and Multinomial Outputs

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6.2.2  
> **Prerequisites:** [Section 3.7](../chapter-03-probability-information-theory/section-07-kl-divergence-and-cross-entropy.md); [Section 4.5](../chapter-04-numerical-computation/section-05-numerically-stable-softmax.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Multi-class classification outputs a **probability distribution** over $k$ classes via the **[softmax](../../GLOSSARY.md#softmax)** function applied to **logits** $\mathbf{z}$. Training minimizes **[cross-entropy](../../GLOSSARY.md#cross-entropy)** — equivalent to Multinoulli maximum likelihood ([Section 3.9](../chapter-03-probability-information-theory/section-09-maximum-likelihood.md)). Goodfellow Section 6.2.2 ties the output layer design to probabilistic modeling and numerical stability.

---

## Softmax Definition

$$
\text{softmax}(\mathbf{z})_i = \frac{\exp(z_i)}{\sum_{j=1}^{k} \exp(z_j)}
$$
> **Readable form:** Class $i$ probability = exponential of logit $i$ divided by sum of exponentials of all logits.

Properties:
- $\hat{y}_i \geq 0$ for all $i$
- $\sum_i \hat{y}_i = 1$
- Invariant to adding constant to all logits (use for stability)

**Logits** $\mathbf{z} = \mathbf{W}\mathbf{h} + \mathbf{b}$ are pre-softmax scores — unbounded reals.

---

## Multinoulli Interpretation

Model assumes $y \sim \text{Multinoulli}(\boldsymbol{\phi})$ with $\boldsymbol{\phi} = \text{softmax}(\mathbf{z})$.

Loss for one-hot label with true class $t$:

$$
L = -\log \hat{y}_t = -z_t + \log\sum_j \exp(z_j)
$$
> **Readable form:** Loss = negative true-class logit plus log-sum-exp of all logits.

This is the stable form — compute via `log_softmax` ([Section 4.5](../chapter-04-numerical-computation/section-05-numerically-stable-softmax.md)).

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.1],
                       [0.1, 2.5, 0.3]])
targets = torch.tensor([0, 1])

loss = F.cross_entropy(logits, targets)
probs = F.softmax(logits, dim=-1)

print(f"Probs:\n{probs}")
print(f"Cross-entropy loss: {loss.item():.4f}")
```

---

## Output Layer Architecture

```python
import torch.nn as nn

class Classifier(nn.Chapter):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)  # logits, no softmax

    def forward(self, x):
        return self.classifier(self.features(x))  # return logits

model = Classifier(784, 256, 10)
criterion = nn.CrossEntropyLoss()  # applies log-softmax + NLL internally
```

**Do not** add `Softmax` before `CrossEntropyLoss` — double softmax and numerical issues.

---

## Inference: Argmax vs Probabilities

**Hard prediction:** $\hat{y} = \arg\max_i \hat{y}_i$

**Soft prediction:** return full $\hat{\mathbf{y}}$ for calibration, ensembling, or uncertainty.

```python
logits = model(x_batch)
probs = F.softmax(logits, dim=-1)
preds = probs.argmax(dim=-1)
confidence = probs.max(dim=-1).values
```

Low confidence → model uncertain — useful for rejection or human review.

---

## Softmax Backpropagation

For cross-entropy loss with softmax, the gradient at logits simplifies beautifully:

$$
\frac{\partial L}{\partial z_i} = \hat{y}_i - y_i
$$
> **Readable form:** Logit gradient = predicted probability minus true label (one-hot).

This elegant form is why softmax + cross-entropy are paired — combined gradient is simple and numerically stable.

```python
# Verify: gradient of CE w.r.t. logits
logits = torch.tensor([[1.0, 2.0, 0.5]], requires_grad=True)
target = torch.tensor([1])
loss = F.cross_entropy(logits, target)
loss.backward()
print(f"dL/dz: {logits.grad}")  # [p0, p1-1, p2] ≈ [0.21, -0.58, 0.37]
```

---

## Multi-Label vs Multi-Class

| Setting | Output | Loss |
|---------|--------|------|
| **Multi-class** (mutually exclusive) | Softmax over $k$ classes | `CrossEntropyLoss` |
| **Multi-label** (independent tags) | Sigmoid per class | `BCEWithLogitsLoss` |

MNIST digits: multi-class. Movie genres (action + comedy): multi-label.

---

## Temperature and Calibration

**Temperature scaling** at inference: $\text{softmax}(\mathbf{z}/T)$ with $T > 1$ softens probabilities — improves calibration without retraining ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Common Mistakes

1. **Softmax before CrossEntropyLoss** — use logits directly.
2. **Wrong `dim` in batched softmax** — `dim=-1` for per-example class distribution.
3. **Using softmax for multi-label** — classes are not mutually exclusive.
4. **Treating logits as probabilities** — need softmax or sigmoid.
5. **Unstable manual implementation** — use `F.cross_entropy` / `log_softmax`.

---

## Key Takeaways

1. Softmax maps logits to a valid probability vector over $k$ classes.
2. Cross-entropy on logits = Multinoulli MLE.
3. Return logits from `forward()`; loss function handles stable softmax.
4. Combined gradient: $\hat{y} - y$ (elegant and stable).
5. Distinguish multi-class (softmax) from multi-label (sigmoid per class).

---

## Label Smoothing with Softmax

Distribute target mass to prevent overconfident logits ([Section 5.4](../chapter-05-machine-learning-basics/section-04-regularization.md)):

$$
\tilde{y}_i = (1 - \alpha)\, \mathbb{1}[i = t] + \frac{\alpha}{k}
$$
> **Readable form:** Smoothed target = mostly true class plus uniform probability over all $k$ classes.

```python
import torch
import torch.nn as nn

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
logits = torch.randn(8, 10)
targets = torch.randint(0, 10, (8,))
loss = criterion(logits, targets)
```

With 10 classes and $\alpha = 0.1$, true class target is 0.91 and each other class is 0.01.

---

## Top-$k$ Accuracy

When exact class ranking matters more than top-1 (ImageNet with similar categories):

```python
import torch

def top_k_accuracy(logits, targets, k=5):
    top_k = logits.topk(k, dim=-1).indices
    correct = top_k.eq(targets.unsqueeze(-1)).any(dim=-1)
    return correct.float().mean().item()

logits = torch.randn(100, 1000)
targets = torch.randint(0, 1000, (100,))
print(f"Top-1: {(logits.argmax(1) == targets).float().mean():.2%}")
print(f"Top-5: {top_k_accuracy(logits, targets, k=5):.2%}")
```

Report top-1 and top-5 for large-scale [classification](../../GLOSSARY.md#classification) benchmarks.

---

## Reflection Questions

1. Why does the softmax gradient simplify to $\hat{y} - y$?
2. When should you return probabilities vs argmax predictions?
3. How does temperature scaling affect calibration at inference?
4. What loss do you use when multiple labels can be active simultaneously?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Section 6.2.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Softmax](../../GLOSSARY.md#softmax) | [Cross-Entropy](../../GLOSSARY.md#cross-entropy)
- [Section 4.5 — Numerically Stable Softmax](../chapter-04-numerical-computation/section-05-numerically-stable-softmax.md)

---

**Next:** [Section 6.8 — Implementation from Scratch](./section-08-implementation-from-scratch.md)
