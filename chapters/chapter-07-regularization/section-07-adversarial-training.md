# Section 7.7: Adversarial Training

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 7.13  
> **Prerequisites:** [Section 7.6](./section-06-dropout.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Adversarial Examples

An **adversarial example** is an input $\mathbf{x}'$ crafted to fool a model while appearing nearly identical to a legitimate input $\mathbf{x}$:

$$
\mathbf{x}' = \mathbf{x} + \boldsymbol{\delta}, \quad \|\boldsymbol{\delta}\|_\infty \leq \epsilon, \quad f(\mathbf{x}') \neq f(\mathbf{x})
$$
> **Readable form:** Perturbed input = original plus small bounded perturbation that changes the model's prediction.

Szegedy et al. (2013) showed deep networks are **surprisingly fragile**: imperceptible pixel changes cause confident misclassification. This reveals that high test accuracy does not imply **robust** decision boundaries.

---

## Linear Explanation in High Dimensions

Goodfellow et al. (2014) argue adversarial examples arise partly from **linear behavior** in high-dimensional spaces. For weight vector $\mathbf{w}$ and perturbation $\boldsymbol{\eta}$:

$$
\mathbf{w}^\top (\mathbf{x} + \boldsymbol{\eta}) = \mathbf{w}^\top \mathbf{x} + \mathbf{w}^\top \boldsymbol{\eta}
$$
> **Readable form:** Linear classifier output shifts by w-dot-eta - even tiny eta aligned with w can flip the sign.

In $d$ dimensions, an $\ell_\infty$ perturbation of magnitude $\epsilon$ per coordinate can shift the dot product by up to $\epsilon \|\mathbf{w}\|_1$. High dimensionality amplifies small coordinated changes.

ReLU networks are **piecewise linear** - within each linear region, the same intuition applies.

---

## Attack Methods Overview

| Attack | Type | Description |
|--------|------|-------------|
| FGSM | One-step gradient | Fast gradient sign method |
| PGD | Iterative | Projected gradient descent; stronger |
| C&W | Optimization | Minimize perturbation norm |
| Black-box | Query-based | No gradient access |

This section focuses on **FGSM** and **adversarial training** - the primary regularization response.

---

## Fast Gradient Sign Method (FGSM)

Given loss $L(f(\mathbf{x}), y)$, FGSM constructs:

$$
\mathbf{x}' = \mathbf{x} + \epsilon \cdot \text{sign}\big(\nabla_{\mathbf{x}} L(f(\mathbf{x}), y)\big)
$$
> **Readable form:** Adversarial input = original plus epsilon times the sign of the loss gradient with respect to the input.

The perturbation pushes $\mathbf{x}$ in the direction that **maximally increases loss** within an $\ell_\infty$ ball of radius $\epsilon$.

```python
import torch

def fgsm_attack(model, x, y, epsilon=0.03):
  """Untargeted FGSM - maximizes loss on true label."""
  x_adv = x.clone().detach().requires_grad_(True)
  logits = model(x_adv)
  loss = torch.nn.functional.cross_entropy(logits, y)
  loss.backward()
  perturbation = epsilon * x_adv.grad.sign()
  x_adv = (x + perturbation).detach()
  # Clip to valid input range, e.g. [0, 1] for images
  x_adv = torch.clamp(x_adv, 0.0, 1.0)
  return x_adv
```

Typical $\epsilon$ values: $8/255 \approx 0.031$ for ImageNet-scale images.

---

## Adversarial Training Objective

**Adversarial training** (Goodfellow et al., 2014) augments the training objective with adversarial examples:

$$
\min_\theta \; \mathbb{E}_{(\mathbf{x},y)} \Big[ \max_{\|\boldsymbol{\delta}\|_\infty \leq \epsilon} L\big(f(\mathbf{x}+\boldsymbol{\delta}; \theta), y\big) \Big]
$$
> **Readable form:** Minimize expected loss on the worst-case perturbed inputs within epsilon of each training point.

This is **minimax** optimization: the inner max finds hard examples; the outer min updates weights to resist them. It acts as a strong regularizer encouraging **smooth, stable** decision boundaries near data.

---

## Training Loop with FGSM

```python
def adversarial_training_step(model, x, y, optimizer, epsilon=0.03):
  model.train()
  # Standard clean batch loss
  logits_clean = model(x)
  loss_clean = torch.nn.functional.cross_entropy(logits_clean, y)

  # Generate adversarial examples
  x_adv = fgsm_attack(model, x, y, epsilon=epsilon)
  logits_adv = model(x_adv)
  loss_adv = torch.nn.functional.cross_entropy(logits_adv, y)

  # Combined objective
  loss = 0.5 * loss_clean + 0.5 * loss_adv
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()
  return loss.item()
```

Stronger attacks (PGD) during training yield more robust models but increase compute cost.

---

## Tradeoffs: Robustness vs Accuracy

| Effect | Clean accuracy | Adversarial accuracy |
|--------|----------------|----------------------|
| Standard training | High | Very low |
| Adversarial training | Slightly lower | Much higher |
| Heavy augmentation only | Moderate gain | Limited |

**Robustness-accuracy tradeoff** (Tsipras et al., 2018): there may be fundamental tension - features useful for clean classification can be vulnerable to perturbation.

Do not assume adversarial training fixes all generalization issues; it targets a specific threat model ($\ell_\infty$ bounded perturbations).

---

## Threat Models

Adversarial robustness is defined relative to a **threat model**:

| Constraint | Norm | Typical use |
|------------|------|-------------|
| $\|\boldsymbol{\delta}\|_\infty \leq \epsilon$ | Chebyshev | FGSM, PGD |
| $\|\boldsymbol{\delta}\|_2 \leq \epsilon$ | Euclidean | Physical-world attacks |
| $\|\boldsymbol{\delta}\|_0 \leq k$ | Sparse | Patch attacks |

Defending against one norm does not guarantee defense against another.

---

## Adversarial Examples as Regularization

View adversarial training as **data-dependent worst-case augmentation**:

- Standard augmentation: hand-designed transforms (rotate, crop)
- Adversarial augmentation: model-informed transforms maximizing loss

Both expand the training distribution. Adversarial examples target **model blind spots** specifically.

---

## Certified vs Empirical Robustness

| Approach | Guarantee |
|----------|-----------|
| Empirical (PGD training) | Resists known attacks; no proof |
| Certified (interval bound propagation) | Provable bounds on output change |

Certified methods are computationally expensive and often sacrifice clean accuracy further. Research area, not yet standard practice.

---

## Practical Recommendations

1. **Evaluate robustness** separately from clean accuracy - report both.
2. Start with FGSM adversarial training; upgrade to PGD for stronger models.
3. Use smaller $\epsilon$ initially; increase as training stabilizes.
4. Combine with standard augmentation and L2 - adversarial training is not a full substitute.
5. For deployment in adversarial environments (spam, malware), robustness is critical; for benign settings, weigh compute cost.

---

## Connection to Other Regularizers

| Technique | Overlap with adversarial training |
|-----------|-----------------------------------|
| Input noise | Random perturbations vs gradient-directed |
| Data augmentation | Hand-crafted vs learned perturbations |
| L2 weight decay | Smoother functions; partial robustness |
| Mixup | Linear interpolation between examples |

Adversarial training is **complementary** but expensive - reserve for security-sensitive applications or research.

---

## Detecting Adversarial Examples

Defense strategies beyond training:

- **Adversarial detection** networks
- Input preprocessing (JPEG compression, bit depth reduction)
- Ensemble disagreement

Detection is an arms race; training-time robustness remains the most reliable approach discussed in Goodfellow.

---

## Evaluation Protocol

```python
def evaluate_robustness(model, test_loader, epsilon=0.03):
  model.eval()
  clean_correct, adv_correct, total = 0, 0, 0
  for x, y in test_loader:
    with torch.no_grad():
      clean_correct += model(x).argmax(1).eq(y).sum().item()
    x_adv = fgsm_attack(model, x, y, epsilon)
    with torch.no_grad():
      adv_correct += model(x_adv).argmax(1).eq(y).sum().item()
    total += y.size(0)
  return clean_correct / total, adv_correct / total
```

Report **robust accuracy** alongside clean accuracy in all security-relevant benchmarks.

---

## Key Takeaways

1. Adversarial examples exploit **high-dimensional linearity** and piecewise-linear networks.
2. FGSM generates perturbations via $\text{sign}(\nabla_\mathbf{x} L)$ in one gradient step.
3. Adversarial training solves a **minimax** problem - hardest examples within $\epsilon$.
4. Robustness often trades off with **clean accuracy**; evaluate both metrics.
5. Threat model choice ($\ell_\infty$, $\ell_2$) defines what "robust" means.

---

## Reflection Questions

1. Why can a model with 99% test accuracy fail on adversarial examples with $\epsilon = 8/255$?
2. Is adversarial training a form of data augmentation? How does it differ from random Gaussian noise?
3. Why might adversarial training increase training time substantially?
4. Can you achieve robustness without sacrificing clean accuracy? What does the literature suggest?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 7.13. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goodfellow, I., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *ICLR*.
- Madry, A., et al. (2017). Towards deep learning models resistant to adversarial attacks. *ICLR*.

---

**Next:** [Section 7.8 - Semi-Supervised Learning](./section-08-semi-supervised-learning.md)
