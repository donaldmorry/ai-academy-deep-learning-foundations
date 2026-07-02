# Section 5.2: Capacity and Overfitting

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 5.2  
> **Prerequisites:** [Section 5.1](./section-01-learning-algorithms.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Capacity** measures how flexibly a model can fit diverse functions. High [capacity](../../GLOSSARY.md#capacity) lets the model match complex patterns — but also memorize noise. **Overfitting** occurs when training error is low but test error is high; **underfitting** when the model is too simple to capture the signal even on training data.

Goodfellow describes the classic U-shaped risk curve as capacity increases: underfitting → sweet spot → overfitting. Modern deep networks complicate this picture (double descent), but the core tension remains central to all of machine learning.

---

## Underfitting, Overfitting, and Just Right

| Regime | Training error | Test error | Diagnosis |
|--------|---------------|------------|-----------|
| Underfitting | High | High | Model too simple |
| Good fit | Low | Low | Appropriate capacity |
| Overfitting | Very low | High | Model memorizing noise |

> **Analogy:** Underfitting = using a ruler to trace a curve. Overfitting = using a 1000-piece jigsaw to connect 20 dots exactly — perfect on training dots, wild between them.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

np.random.seed(42)
X = np.sort(np.random.uniform(-3, 3, 30)).reshape(-1, 1)
y = np.sin(X).ravel() + np.random.randn(30) * 0.3

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

for degree in [1, 3, 15]:
    poly = PolynomialFeatures(degree)
    model = LinearRegression().fit(poly.fit_transform(X_train), y_train)
    train_err = np.mean((model.predict(poly.transform(X_train)) - y_train)**2)
    test_err = np.mean((model.predict(poly.transform(X_test)) - y_test)**2)
    print(f"Degree {degree:2d}: train MSE={train_err:.4f}, test MSE={test_err:.4f}")
# Degree 1: underfit (high both)
# Degree 3: good fit
# Degree 15: overfit (low train, high test)
```

---

## Capacity: Formal Intuition

**Capacity** is not simply parameter count, but the richness of the **hypothesis class** $\mathcal{F}$:

- Linear model in 2D: lines only
- Degree-15 polynomial: very wiggly curves
- Deep network with $10^6$ parameters: enormously rich $\mathcal{F}$

**VC dimension** (Vapnik-Chervonenkis) is a classical capacity measure: the largest number of points the model can shatter (fit any labeling). Higher VC dimension → higher capacity → more overfitting risk with fixed data.

Deep networks have VC dimension scaling with parameters and depth — explaining why they need large datasets and [regularization](../chapter-07-regularization/README.md).

---

## The U-Shaped Curve

As capacity increases (left to right):

1. **Underfitting region:** both train and test error high — model misses structure
2. **Sweet spot:** train and test error both low
3. **Overfitting region:** train error continues dropping, test error rises

```
Error
  |    test error
  |   /‾‾‾‾\___
  |  /        ‾‾‾
  | /  train error
  |/________________
       capacity →
```

**Goal of model selection:** find the capacity sweet spot for your dataset size.

---

## Modern Twist: Double Descent

Recent research shows that beyond the classical U-curve, **very large** overparameterized models can enter a **second descent** where test error decreases again — interpolating the training data yet generalizing well. This challenges the simple capacity story but does not eliminate overfitting in all regimes.

Practical takeaway: more parameters can help *if* combined with enough data, proper regularization, and appropriate optimization.

---

## Detecting Overfitting

Monitor **learning curves** — train and validation error vs epoch or training set size:

```python
# Conceptual monitoring loop
train_losses, val_losses = [], []

for epoch in range(epochs):
    train_loss = train_one_epoch(model, train_loader)
    val_loss = evaluate(model, val_loader)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss > min(val_losses) * 1.1:  # val worsening
        print(f"Possible overfitting at epoch {epoch}")
```

Signs:
- Train loss ↓ while val loss ↑
- Large gap between train and val accuracy
- Perfect training accuracy with mediocre validation

---

## Remedies for Overfitting

| Strategy | Mechanism |
|----------|-----------|
| More training data | Harder to memorize |
| Reduce capacity | Fewer parameters, simpler architecture |
| [Regularization](./section-04-regularization.md) | Penalize complex weights |
| Early stopping | Stop before val error rises |
| Dropout / augmentation | [Chapter 07](../chapter-07-regularization/README.md) |
| Better features / architecture | Inductive bias |

---

## Remedies for Underfitting

- Increase capacity (more layers, wider layers)
- Train longer (more epochs)
- Reduce regularization strength
- Add relevant features or use deeper representations
- Lower learning rate if optimization incomplete

---

## Capacity vs Dataset Size

Rule of thumb: need enough data relative to capacity. A 100-million-parameter model on 1000 examples will overfit catastrophically. ImageNet (1.2M images) supports ResNet-scale models; MNIST (60K) works with smaller networks.

**Data scaling laws:** larger models continue improving with proportionally more data — motivating web-scale training.

---

## Visualizing Learning Curves

Plotting error vs training set size reveals whether more data will help:

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve
from sklearn.tree import DecisionTreeClassifier

X = np.random.randn(500, 10)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

train_sizes, train_scores, val_scores = learning_curve(
    DecisionTreeClassifier(max_depth=15), X, y,
    train_sizes=np.linspace(0.1, 1.0, 8), cv=5, scoring='accuracy'
)

plt.plot(train_sizes, train_scores.mean(axis=1), label='Train')
plt.plot(train_sizes, val_scores.mean(axis=1), label='Validation')
plt.xlabel('Training set size')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Large gap → overfitting; both low → underfitting')
```

If validation error plateaus while train-val gap remains wide, more data alone may not close the gap — reduce [capacity](../../GLOSSARY.md#capacity) or add [regularization](./section-04-regularization.md).

---

## Double Descent: A Minimal Simulation

Classical U-curve breaks down in the **interpolation regime** — models with capacity exceeding dataset size can generalize again:

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

np.random.seed(0)
X = np.linspace(-1, 1, 40).reshape(-1, 1)
y = np.sin(3 * X).ravel() + np.random.randn(40) * 0.2

degrees = range(1, 35)
cv_errors = []
for d in degrees:
    poly = PolynomialFeatures(d)
    X_poly = poly.fit_transform(X)
    scores = cross_val_score(Ridge(alpha=1e-6), X_poly, y, cv=5,
                             scoring='neg_mean_squared_error')
    cv_errors.append(-scores.mean())

# Plot cv_errors vs degrees — watch for second descent past degree ~20
print(f"Min CV error at degree {degrees[np.argmin(cv_errors)]}")
```

---

## Effective Capacity vs Parameter Count

Two models with equal parameter counts can have different **effective capacity**:

- A CNN with weight sharing has lower capacity per parameter than a fully connected network on pixels.
- [Dropout](../../GLOSSARY.md#dropout) randomly disables units — reducing effective width each step.
- Batch normalization changes the function class reachable during training.

Capacity is a property of the hypothesis class **and** the training dynamics, not a simple headcount.

---

## Common Mistakes

1. **Judging by training accuracy alone** — 100% train accuracy may mean overfitting.
2. **Increasing capacity when underfitting, without checking optimization** — may just need more epochs.
3. **Confusing parameters with capacity** — architecture constraints matter, not just count.
4. **Ignoring validation set during training decisions** — use val curves, not train.
5. **Assuming bigger always overfits** — double descent complicates this.

---

## Key Takeaways

1. Capacity = flexibility of hypothesis class; too high → overfitting, too low → underfitting.
2. Overfitting: low train error, high test error — model memorized noise.
3. U-shaped risk curve guides classical model selection.
4. Learning curves diagnose the regime visually.
5. Match capacity to dataset size; regularize when capacity is high.

---

## Reflection Questions

1. How can a model achieve 0 training error but poor test performance?
2. What is the difference between capacity and number of parameters?
3. When would you increase vs decrease model capacity?
4. What does a widening train-val gap on learning curves indicate?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 5.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: Capacity](../../GLOSSARY.md#capacity) | [Overfitting](../../GLOSSARY.md#overfitting)
- Belkin, M., et al. (2019). Reconciling modern machine learning and the bias-variance trade-off. *PNAS*.

---

**Next:** [Section 5.3 — Estimation, Bias, and Variance](./section-03-estimation-bias-and-variance.md)
