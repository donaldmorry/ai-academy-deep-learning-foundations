# Section 5.1: Learning Algorithms

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.1  
> **Prerequisites:** [Chapter 04](../chapter-04-numerical-computation/README.md); [Course 1, Chapter 01](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

A **machine learning algorithm** is a procedure that **improves with experience**. Mitchell's classic definition: a program learns from experience $E$ with respect to task $T$ and performance measure $P$ if its performance on $T$ — as measured by $P$ — improves with $E$.

Goodfellow's Chapter 5.1 unpacks $T$, $P$, and $E$ for modern deep learning. The critical distinction: **learning is the means**, not the task. Walking is the task; learning to walk is the process. Classification is the task; gradient descent on cross-entropy is the learning process.

---

## The Task, $T$

The **task** is what we want the system to do — not how it learns. Tasks are defined by how the system processes an **example**: a vector $\mathbf{x} \in \mathbb{R}^n$ of measured **features**.

Common ML tasks ([machine learning](../../GLOSSARY.md#machine-learning) taxonomy):

| Task | Output | Example |
|------|--------|---------|
| [Classification](../../GLOSSARY.md#classification) | Category $y \in \{1,\ldots,k\}$ | Object recognition |
| Regression | Real number $y \in \mathbb{R}$ | Price prediction |
| Transcription | Sequence of symbols | Speech-to-text |
| Translation | Sequence in target language | EN → FR |
| Structured output | Graphs, segmentations | Parsing, image segmentation |
| Anomaly detection | Normal vs unusual | Fraud detection |
| Generation | New samples | Image synthesis |
| Imputation | Fill missing values | Incomplete medical records |
| Denoising | Clean signal from noisy | Image restoration |

Deep learning excels at tasks where hand-crafted programs fail — vision, speech, language — because features are learned, not engineered.

---

## The Performance Measure, $P$

**Performance measure** $P$ quantifies success. Must align with the real-world goal:

- **Accuracy** — fraction correct (misleading on imbalanced data)
- **Precision / Recall / F1** — tradeoff for rare positive class
- **MSE / MAE** — regression error magnitude
- **Log-likelihood** — probabilistic fit quality
- **BLEU / ROUGE** — translation/summarization quality

**Pitfall:** optimizing proxy $P$ that does not match deployment goals. Click-through rate optimization may not equal user satisfaction.

```python
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

y_true = np.array([0, 0, 0, 0, 0, 1, 1])  # 71% class 0
y_pred = np.array([0, 0, 0, 0, 0, 0, 0])  # always predict 0

print(f"Accuracy: {accuracy_score(y_true, y_pred):.2%}")  # 71% — looks OK!
print(f"F1:        {f1_score(y_true, y_pred):.2f}")        # 0.0 — useless
```

---

## The Experience, $E$

**Experience** $E$ is the data or environment the learner observes:

| Type | Description | Example |
|------|-------------|---------|
| **Dataset** | Fixed labeled examples | ImageNet training set |
| **Stream** | Continuous unlabeled data | Web crawl for self-supervised |
| **Environment interaction** | Rewards and states | Game-playing RL agent |

**Supervised learning:** $E$ = labeled pairs $(\mathbf{x}^{(i)}, y^{(i)})$.  
**Unsupervised learning:** $E$ = unlabeled $\mathbf{x}^{(i)}$ only.  
**Reinforcement learning:** $E$ = sequences of $(s, a, r)$ tuples.

---

## Generalization: The Central Goal

The purpose of learning is **generalization** — performing well on **new, unseen** examples drawn from the same distribution as training data.

Partition data:

| Set | Role |
|-----|------|
| **Training set** | Update parameters |
| **Validation set** | Tune hyperparameters, early stopping |
| **Test set** | Final unbiased performance estimate |

**Generalization error** (true risk):

$$
R(f) = \mathbb{E}_{(\mathbf{x}, y) \sim p_{\text{data}}}[L(f(\mathbf{x}), y)]
$$
> **Readable form:** True error = expected loss over the real data distribution.

**[Empirical risk](../../GLOSSARY.md#empirical-risk)** (training error):

$$
\hat{R}(f) = \frac{1}{m}\sum_{i=1}^{m} L(f(\mathbf{x}^{(i)}), y^{(i)})
$$
> **Readable form:** Training error = average loss on training set.

Gap between $\hat{R}$ and $R$ is [overfitting](../../GLOSSARY.md#overfitting) when $\hat{R} \ll R$ ([Section 5.2](./section-02-capacity-and-overfitting.md)).

---

## Empirical Risk Minimization (ERM)

The standard recipe: choose hypothesis $f$ from class $\mathcal{F}$ minimizing empirical risk:

$$
\hat{f} = \arg\min_{f \in \mathcal{F}} \hat{R}(f)
$$
> **Readable form:** Best model = one with lowest average training loss in the allowed family.

For neural networks, $\mathcal{F}$ is the set of all functions representable by the architecture, and minimization uses [gradient descent](../../GLOSSARY.md#gradient-descent) ([Chapter 04](../chapter-04-numerical-computation/README.md)).

ERM is connected to MLE ([Section 3.9](../chapter-03-probability-information-theory/section-09-maximum-likelihood.md)): minimizing NLL = minimizing KL to empirical distribution.

---

## Example: MNIST as $(T, P, E)$

- **Task $T$:** classify $28 \times 28$ grayscale images into digits $\{0,\ldots,9\}$
- **Performance $P$:** classification accuracy (or cross-entropy loss)
- **Experience $E$:** 60,000 labeled training images

```python
import torch
from torchvision import datasets, transforms

train = datasets.MNIST(root='./data', train=True, download=True,
                       transform=transforms.ToTensor())
test = datasets.MNIST(root='./data', train=False, transform=transforms.ToTensor())

print(f"Training experience: {len(train)} examples")
print(f"Test measure set:      {len(test)} examples")
print(f"Feature dim:           {train[0][0].numel()} (= 28×28)")
```

---

## Batch, Online, and Epoch Training

- **Batch learning:** process entire dataset per update (rare at scale)
- **Online learning:** one example per update (noisy, adaptive)
- **Mini-batch:** compromise — $b$ examples per update ([Section 5.9](./section-09-stochastic-gradient-descent.md))

An **epoch** is one full pass through the training set.

---

## Distribution Shift and Out-of-Distribution Data

Generalization assumes train and test data share the same distribution $p_{\text{data}}$. **Distribution shift** violates this — the model optimizes $P$ on one distribution but deploys on another.

| Shift type | Example | Symptom |
|------------|---------|---------|
| Covariate | New camera sensor | Accuracy drop on new hardware |
| Label | Spam tactics evolve | Rising false negatives |
| Concept | User preferences change | Stale recommendations |

Monitor **out-of-distribution (OOD)** performance separately from validation metrics. Retrain or fine-tune when deployment drift exceeds a threshold ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Worked Example: Empirical Risk in PyTorch

Compute $\hat{R}(f)$ for a linear classifier on a toy dataset:

$$
\hat{R}(f) = \frac{1}{m}\sum_{i=1}^{m} \mathbb{1}[f(\mathbf{x}^{(i)}) \neq y^{(i)}]
$$
> **Readable form:** Empirical risk (classification) = fraction of misclassified training examples.

```python
import torch
import torch.nn as nn

X = torch.randn(100, 4)
y = (X[:, 0] + X[:, 1] > 0).long()

model = nn.Linear(4, 2)
criterion = nn.CrossEntropyLoss(reduction='mean')

logits = model(X)
empirical_risk_ce = criterion(logits, y).item()
empirical_risk_01 = (logits.argmax(1) != y).float().mean().item()

print(f"Empirical risk (CE):  {empirical_risk_ce:.4f}")
print(f"Empirical risk (0/1): {empirical_risk_01:.2%}")
```

Cross-entropy is a smooth surrogate for 0/1 loss — easier to optimize via [gradient descent](../../GLOSSARY.md#gradient-descent).

---

## Online Learning and Non-Stationary Experience

When experience $E$ is a **stream** rather than a fixed dataset, the learner must adapt continuously. **Online learning** updates after each example; **continual learning** must avoid catastrophic forgetting of prior tasks.

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta_t \nabla_{\boldsymbol{\theta}} L(f(\mathbf{x}_t; \boldsymbol{\theta}), y_t)
$$
> **Readable form:** Each new example triggers one gradient update — the model tracks a moving distribution.

Production systems (recommendation feeds, fraud detection) often blend batch retraining with online updates to handle evolving $E$.

---

## Common Mistakes

1. **Tuning on test set** — test $P$ becomes optimistically biased.
2. **Optimizing accuracy on imbalanced data** — high accuracy, zero F1.
3. **Confusing task with learning algorithm** — "my task is gradient descent."
4. **Ignoring distribution shift** — train and deploy distributions differ.
5. **Reporting training error as performance** — meaningless without generalization.

---

## Key Takeaways

1. Mitchell's $(T, P, E)$ framework structures every ML problem.
2. Generalization to unseen data is the goal — not memorizing training set.
3. Empirical risk minimization + gradient descent is the deep learning recipe.
4. Train/validation/test splits serve distinct purposes — do not contaminate.
5. Performance measure $P$ must align with real-world objectives.

---

## Reflection Questions

1. For a spam filter, identify $T$, $P$, and $E$ concretely.
2. Why is high accuracy misleading on a 99% negative-class dataset?
3. How does empirical risk minimization relate to maximum likelihood?
4. What goes wrong if you tune hyperparameters on the test set?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.
- [GLOSSARY: Empirical Risk](../../GLOSSARY.md#empirical-risk)

---

**Next:** [Section 5.2 — Capacity and Overfitting](./section-02-capacity-and-overfitting.md)



