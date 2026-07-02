# Section 7.8: Semi-Supervised Learning

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 7.14  
> **Prerequisites:** [Section 7.7](./section-07-adversarial-training.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Learning from Limited Labels

**Semi-supervised learning** (SSL) uses a large pool of **unlabeled** data $\{\mathbf{x}^{(u)}\}$ alongside a smaller labeled set $\{(\mathbf{x}^{(l)}, y^{(l)})\}$. In deep learning, labels are expensive (medical imaging, rare events) but unlabeled data is abundant (web images, text corpora).

Goodfellow positions SSL at the intersection of **regularization** and **representation learning**: unlabeled data constrains the model to learn structure consistent with the data manifold, reducing effective capacity for spurious solutions.

---

## The Manifold Hypothesis

Real-world high-dimensional data (images, speech) concentrate on **low-dimensional manifolds** embedded in pixel space. The manifold hypothesis states:

$$
p_{\text{data}}(\mathbf{x}) \approx 0 \quad \text{for most } \mathbf{x} \in \mathbb{R}^d
$$
> **Readable form:** Most random pixel vectors are not valid images - real data lives on a thin subset of space.

Semi-supervised methods assume **smoothness**: nearby points on the manifold should share labels. Unlabeled data helps estimate manifold geometry.

---

## Generative vs Discriminative SSL

| Approach | Idea | Examples |
|----------|------|----------|
| **Generative** | Model $p(\mathbf{x})$ or $p(\mathbf{x}|y)$; classify via Bayes | GMM + labels, VAE hybrids |
| **Discriminative** | Model $p(y|\mathbf{x})$ with unlabeled regularization | Pseudo-labels, consistency training |
| **Hybrid** | Shared representations | Encoder pretraining + fine-tune |

Modern deep SSL is predominantly **discriminative** with consistency or pseudo-label objectives.

---

## Pseudo-Labeling

Train on labeled data, then assign **hard labels** to unlabeled examples where the model is confident:

$$
\hat{y}^{(u)} = \arg\max_y \; p_\theta(y \mid \mathbf{x}^{(u)})
$$
> **Readable form:** Pseudo-label = model's most confident class prediction on unlabeled input.

Add $(\mathbf{x}^{(u)}, \hat{y}^{(u)})$ to training if $\max_y p_\theta(y|\mathbf{x}^{(u)}) > \tau$ for threshold $\tau$.

```python
import torch
import torch.nn.functional as F

def pseudo_label_batch(model, x_unlabeled, threshold=0.95):
  model.eval()
  with torch.no_grad():
    probs = F.softmax(model(x_unlabeled), dim=1)
    confidence, pseudo_y = probs.max(dim=1)
    mask = confidence >= threshold
  return x_unlabeled[mask], pseudo_y[mask], mask.sum().item()
```

**Risks:** Confirmation bias - wrong pseudo-labels reinforce errors. Use high thresholds, curriculum schedules, or soft labels.

---

## Consistency Regularization

Encourage **stable predictions** under perturbation:

$$
\mathcal{L}_{\text{consistency}} = \mathbb{E}_{\mathbf{x}^{(u)}} \Big[ d\big(f(\text{Aug}_1(\mathbf{x}^{(u)})), f(\text{Aug}_2(\mathbf{x}^{(u)}))\big) \Big]
$$
> **Readable form:** Consistency loss = distance between predictions on two augmented views of the same unlabeled point.

Common distance $d$: MSE between probability vectors, KL divergence, or cross-entropy to sharpened teacher predictions.

**Π-model** (Laine & Aila, 2016): two dropout masks on same input should agree.  
**Mean Teacher** (Tarvainen & Valpola, 2017): exponential moving average of weights as teacher.

---

## Combined SSL Objective

$$
\mathcal{L} = \mathcal{L}_{\text{supervised}} + \lambda_u \mathcal{L}_{\text{unsupervised}}
$$
> **Readable form:** Total loss = labeled cross-entropy + lambda_u times unlabeled regularization term.

Typical $\lambda_u$ ramps up during training (**ramp-up schedule**) so the model learns reasonable decision boundaries before trusting unlabeled signal.

```python
def ssl_loss(model, x_l, y_l, x_u, lambda_u=1.0):
  # Supervised term
  logits_l = model(x_l)
  loss_sup = F.cross_entropy(logits_l, y_l)

  # Consistency on unlabeled (two augmentations)
  x_u1 = augment(x_u)
  x_u2 = augment(x_u)
  p1 = F.softmax(model(x_u1), dim=1)
  p2 = F.softmax(model(x_u2), dim=1)
  loss_unsup = F.mse_loss(p1, p2)

  return loss_sup + lambda_u * loss_unsup
```

---

## Entropy Minimization

Encourage **confident** predictions on unlabeled data:

$$
\mathcal{L}_{\text{entropy}} = -\mathbb{E}_{\mathbf{x}^{(u)}} \sum_k p_\theta(y=k|\mathbf{x}^{(u)}) \log p_\theta(y=k|\mathbf{x}^{(u)})
$$
> **Readable form:** Minimize prediction entropy - push unlabeled outputs toward low-uncertainty (but not necessarily correct) classes.

Use with care: minimizing entropy alone can collapse to predicting one class. Combine with consistency or supervised loss.

---

## Transductive vs Inductive Learning

| Setting | Goal |
|---------|------|
| **Inductive** | Learn $f$ that generalizes to new test points |
| **Transductive** | Label specific unlabeled points in the training pool |

Label propagation and graph-based methods are transductive. Deep SSL methods target inductive generalization.

---

## Pretraining Then Fine-Tuning

A practical SSL pipeline:

1. **Self-supervised pretraining** on unlabeled data (contrastive learning, masked prediction - see [Chapter 15](../chapter-15-representation-learning/README.md))
2. **Supervised fine-tuning** on labeled subset

This is the dominant paradigm in vision (SimCLR, MoCo) and language (BERT). Goodfellow's semi-supervised section foreshadows this two-stage approach.

---

## When Semi-Supervised Learning Helps

| Condition | Benefit |
|-----------|---------|
| Few labels, many unlabeled | High |
| Unlabeled from same distribution | High |
| Strong augmentations available | High |
| Abundant cheap labels | Low - supervised may suffice |
| Distribution shift in unlabeled data | Risky - hurts performance |

---

## Failure Modes

1. **Confirmation bias** in pseudo-labeling loops
2. **Class imbalance** amplified by pseudo-labels
3. **Distribution mismatch** between labeled and unlabeled pools
4. **Over-strong consistency** before model is warm-started
5. **Trivial solutions** - constant predictions satisfy consistency

Mitigations: ramp-up schedules, mixup on labeled data, confidence thresholds, EMA teachers.

---

## Relation to Other Regularization

| Technique | Connection |
|-----------|------------|
| Data augmentation | Provides $\text{Aug}_1, \text{Aug}_2$ for consistency |
| Dropout | Π-model uses dropout as stochastic augmentation |
| L2 / early stopping | Still needed; SSL adds data not replace regularization |
| Adversarial training | Different axis - robustness vs label efficiency |

SSL **increases effective training data**; traditional regularizers **constrain hypothesis class**.

---

## Modern Methods Preview

| Method | Key idea |
|--------|----------|
| FixMatch | Weak aug pseudo-label + strong aug consistency |
| MixMatch | Mixup on labeled and unlabeled |
| UDA | Advanced augmentation + consistency |
| Noisy Student | Self-training with larger student model |

These extend the principles in Goodfellow §7.14 with stronger augmentations and curriculum design.

---

## Evaluation Protocol

Always report:

1. **Labeled-only baseline** (same architecture, no SSL)
2. **Full supervised** (if all labels available - upper bound reference)
3. **SSL with varying label fractions** (1%, 10%, 100%)

Use the **same** architecture and hyperparameter budget for fair comparison.

---

## PyTorch Training Sketch

```python
for epoch in range(num_epochs):
  lambda_u = ramp_up(epoch, max_lambda=1.0, ramp_epochs=30)
  for (x_l, y_l), x_u in zip(labeled_loader, unlabeled_loader):
    loss = ssl_loss(model, x_l, y_l, x_u, lambda_u=lambda_u)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

Ensure unlabeled loader is large enough; cycle if needed.

---

## Key Takeaways

1. Semi-supervised learning exploits **unlabeled data** via manifold and smoothness assumptions.
2. **Pseudo-labeling** adds confident predictions as training targets; beware confirmation bias.
3. **Consistency regularization** penalizes prediction disagreement under augmentation.
4. Combine supervised and unsupervised losses with **ramp-up** schedules for $\lambda_u$.
5. Modern practice often uses **pretrain + fine-tune** as the dominant SSL paradigm.

---

## Reflection Questions

1. Why does consistency regularization require meaningful augmentations?
2. What happens if pseudo-label threshold $\tau$ is set too low?
3. How does SSL differ from transductive label propagation?
4. When would you prefer gathering more labeled data over SSL?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 7.14. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Laine, S., & Aila, T. (2016). Temporal ensembling for semi-supervised learning. *ICLR*.
- Sohn, K., et al. (2020). FixMatch: Simplifying semi-supervised learning with consistency and confidence. *NeurIPS*.

---

**Next:** [Chapter 08 - Optimization for Training Deep Models](../chapter-08-optimization/README.md)



