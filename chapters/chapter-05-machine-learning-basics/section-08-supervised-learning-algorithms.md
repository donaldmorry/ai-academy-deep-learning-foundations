# Section 5.8: Supervised Learning Algorithms

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.7  
> **Prerequisites:** [Section 5.1](./section-01-learning-algorithms.md); [Section 3.9](../chapter-03-probability-information-theory/section-09-maximum-likelihood.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**[Supervised learning](../../GLOSSARY.md#supervised-learning)** learns a mapping $f: \mathcal{X} \to \mathcal{Y}$ from labeled examples $\{(\mathbf{x}^{(i)}, y^{(i)})\}$. Goodfellow Chapter 5.7 reviews the two workhorse algorithms — **linear regression** and **logistic regression** — showing how they emerge from MLE under Gaussian and Bernoulli assumptions, and how they foreshadow deep networks.

---

## Linear Regression

Model: $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$.

**MLE** under Gaussian noise $\epsilon \sim \mathcal{N}(0, \sigma^2)$:

$$
y = \mathbf{w}^\top \mathbf{x} + b + \epsilon \quad \Rightarrow \quad \text{minimize } \sum_i (y^{(i)} - \hat{y}^{(i)})^2
$$
> **Readable form:** Gaussian noise assumption → minimize sum of squared errors.

**Closed-form solution:** normal equations ([Section 4.8](../chapter-04-numerical-computation/section-08-linear-least-squares.md)).

```python
import torch
import torch.nn as nn

model = nn.Linear(in_features=10, out_features=1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = nn.MSELoss()  # Gaussian MLE

for epoch in range(100):
    pred = model(X_train)
    loss = criterion(pred, y_train.unsqueeze(1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

## Logistic Regression

Binary [classification](../../GLOSSARY.md#classification): model $P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$.

**MLE** under Bernoulli:

$$
L = -\sum_i \left[y^{(i)}\log\hat{p}^{(i)} + (1-y^{(i)})\log(1-\hat{p}^{(i)})\right]
$$
> **Readable form:** Bernoulli MLE → binary cross-entropy loss.

Despite "regression" in the name, logistic regression is a **classifier** — the linear model in log-odds space.

```python
import torch
import torch.nn as nn

classifier = nn.Linear(20, 1)
optimizer = torch.optim.Adam(classifier.parameters(), lr=0.01)
criterion = nn.BCEWithLogitsLoss()  # stable Bernoulli MLE

for epoch in range(100):
    logits = classifier(X_train).squeeze()
    loss = criterion(logits, y_train.float())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

## Multiclass: Softmax Regression

Generalizes logistic regression to $k$ classes:

$$
P(y = j \mid \mathbf{x}) = \text{softmax}(\mathbf{W}\mathbf{x} + \mathbf{b})_j
$$
> **Readable form:** Multinoulli MLE → categorical cross-entropy.

This is a single-layer neural network — the output layer of every deep classifier ([Section 6.7](../chapter-06-deep-feedforward-networks/section-07-softmax-and-multinomial-outputs.md)).

---

## Feature Engineering vs End-to-End Learning

**Classical pipeline:**
1. Hand-craft features (SIFT, bag-of-words)
2. Train linear/logistic model on features

**Deep learning pipeline:**
1. Raw input → stacked nonlinear layers learn features
2. Output layer = logistic/softmax regression on learned features

Goodfellow's deep feedforward networks ([Chapter 06](../chapter-06-deep-feedforward-networks/README.md)) replace step 1 with learned representations.

---

## Decision Boundaries

- **Linear regression:** hyperplane minimizing squared distance
- **Logistic regression:** linear decision boundary where $P(y=1) = 0.5$, i.e., $\mathbf{w}^\top\mathbf{x} + b = 0$
- **Kernel SVM / neural nets:** nonlinear boundaries

```python
import numpy as np

# Logistic regression decision boundary: w·x + b = 0
w = np.array([2.0, -1.0])
b = -0.5

# Point on boundary?
x_boundary = np.array([0.25, 0.0])
print(f"w·x + b = {w @ x_boundary + b:.4f}")  # ≈ 0
```

---

## Regularized Linear Models

| Model | Penalty | Effect |
|-------|---------|--------|
| Ridge (L2) | $\lambda\|\mathbf{w}\|^2$ | Shrinks all weights |
| Lasso (L1) | $\lambda\|\mathbf{w}\|_1$ | Sparse features |
| Elastic net | L1 + L2 | Sparse + grouped |

Same penalties appear as weight decay in neural networks ([Section 5.4](./section-04-regularization.md)).

---

## Connection to Course 1

Course 1 operationalizes these ideas in scikit-learn and Keras:
- [Chapter 02 — Regression](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-02-regression-models/README.md)
- [Chapter 03 — Classification](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-03-classification-models/README.md)
- [Chapter 09 — Neural Networks](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-09-neural-networks/README.md)

Course 3 explains *why* MSE and cross-entropy are the right losses.

---

## Common Mistakes

1. **Using MSE for classification** — wrong distributional assumption.
2. **Applying sigmoid before BCELoss** — use BCEWithLogitsLoss.
3. **Forgetting to standardize features** for linear/logistic regression.
4. **Expecting linear model for nonlinear data** — need features or depth.
5. **Interpreting logistic "regression" as regression** — it's classification.

---

## Key Takeaways

1. Linear regression = Gaussian MLE → MSE loss.
2. Logistic regression = Bernoulli MLE → binary cross-entropy.
3. Softmax regression = Multinoulli MLE → categorical cross-entropy.
4. Deep networks learn features; output layer is generalized logistic regression.
5. Regularization connects to Bayesian priors.

---

## Closed-Form Linear Regression

When $X^\top X$ is well-conditioned, the MLE solution is explicit:

$$
\hat{\mathbf{w}} = (X^\top X)^{-1} X^\top \mathbf{y}
$$
> **Readable form:** Optimal weights = inverse covariance of features times feature-target correlation.

```python
import numpy as np

np.random.seed(0)
n, d = 100, 5
X = np.random.randn(n, d)
w_true = np.array([1.0, -0.5, 0.0, 2.0, 0.0])
y = X @ w_true + np.random.randn(n) * 0.1

X_b = np.column_stack([X, np.ones(n)])
w_closed = np.linalg.lstsq(X_b, y, rcond=None)[0]
print(f"Recovered weights: {w_closed[:d]}")
print(f"True weights:        {w_true}")
```

Compare with iterative SGD — closed form is exact but scales poorly when $d$ is large or $X^\top X$ is ill-conditioned ([Section 4.2](../chapter-04-numerical-computation/section-02-ill-conditioning.md)).

---

## Multiclass Softmax Regression in PyTorch

Softmax regression is a single linear layer — the prototype for deep classifiers:

```python
import torch
import torch.nn as nn

X = torch.randn(128, 20)
y = torch.randint(0, 5, (128,))

model = nn.Linear(20, 5)  # softmax regression
opt = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(100):
    opt.zero_grad()
    loss = nn.CrossEntropyLoss()(model(X), y)
    loss.backward()
    opt.step()

acc = (model(X).argmax(1) == y).float().mean()
print(f"Training accuracy: {acc:.2%}")
```

Adding hidden layers between $X$ and the linear output transforms this into a deep [MLP](../../GLOSSARY.md#mlp) ([Chapter 06](../chapter-06-deep-feedforward-networks/README.md)).

---

## Reflection Questions

1. Derive why Gaussian noise assumption leads to MSE loss.
2. Why is `BCEWithLogitsLoss` preferred over `BCELoss(sigmoid(x), y)`?
3. When would ridge regression outperform an unregularized linear model?
4. How is softmax regression related to logistic regression?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Course 1 — [Chapter 03: Classification Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-03-classification-models/README.md)

---

**Next:** [Section 5.9 — Stochastic Gradient Descent](./section-09-stochastic-gradient-descent.md)
