# Section 8.1: How Learning Differs from Pure Optimization

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.1  
> **Prerequisites:** [Chapter 07 - Regularization](../chapter-07-regularization/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Two Different Goals

**Optimization** finds parameters $\theta$ that minimize a training objective $J(\theta)$. **Machine learning** seeks parameters that **generalize** to unseen data drawn from $p_{\text{data}}$.

These goals overlap but are not identical. A global minimum of training loss can be a poor solution for test error. Goodfellow's Chapter 8 opens by separating **empirical risk minimization** (what optimizers do) from **statistical learning** (what we actually want).

---

## Empirical Risk Minimization

Given a dataset $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^m$, the **empirical risk** is:

$$
J(\theta) = \frac{1}{m} \sum_{i=1}^{m} L\big(f(\mathbf{x}^{(i)}; \theta), y^{(i)}\big)
$$
> **Readable form:** Training loss = average loss over all training examples.

**ERM** chooses $\theta^* = \arg\min_\theta J(\theta)$. Optimizers (SGD, Adam) approximate this minimization. But $J(\theta)$ is only an **estimate** of true risk:

$$
R(\theta) = \mathbb{E}_{(\mathbf{x}, y) \sim p_{\text{data}}} \big[ L(f(\mathbf{x}; \theta), y) \big]
$$
> **Readable form:** True risk = expected loss over the real data distribution - unknowable in practice.

---

## The Generalization Gap

$$
\text{Gap}(\theta) = R(\theta) - J(\theta)
$$
> **Readable form:** Generalization gap = test performance minus training performance.

Optimizers drive $J(\theta)$ down; **regularization** and **validation** manage the gap. A perfect optimizer that reaches $J(\theta) = 0$ on a flexible model may maximize the gap.

| Concern | Optimization | Learning |
|---------|--------------|----------|
| Objective | $J(\theta)$ on training set | $R(\theta)$ on population |
| Success metric | Training loss → 0 | Low validation/test error |
| Tools | SGD, Adam, LR schedules | Regularization, early stopping, data |
| Failure mode | Stuck in local minima | Overfitting, poor generalization |

---

## Optimization Is a Means, Not the End

Deep learning practice:

1. Define architecture and loss (learning problem)
2. Choose optimizer and hyperparameters (optimization problem)
3. Monitor **validation** metrics (learning problem)
4. Adjust regularization, data, architecture (learning problem)

Steps 2 and 3 can conflict. Faster convergence to low training loss can worsen overfitting if regularization is insufficient.

---

## Underfitting vs Optimization Failure

Diagnose carefully:

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| High train loss, high val loss | Optimization failure or underfitting | More capacity, better LR, train longer |
| Low train loss, high val loss | Overfitting (learning problem) | Regularization, more data |
| Train loss stuck high | Bad initialization, vanishing gradients | Init scheme, architecture |
| Train loss noisy, not decreasing | LR too high | Reduce LR |

**Do not** assume every training failure is an optimization issue.

---

## Local Minima and Saddle Points

Classical optimization feared local minima. In high-dimensional deep networks:

- **Saddle points** (gradient zero, some directions curve up, some down) are more common than local minima
- Many local minima have **similar loss** due to overparameterization
- SGD noise helps escape saddles

Goodfellow argues that **finding a good minimum** matters less than **which minimum** SGD selects - implicit bias toward flat minima that generalize better.

---

## The Role of SGD Noise

Mini-batch SGD uses noisy gradient estimates:

$$
\hat{\mathbf{g}} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} \nabla_\theta L^{(i)} \neq \nabla_\theta J(\theta)
$$
> **Readable form:** Mini-batch gradient is a random subset average - not the true full-batch gradient.

This noise:

- Helps escape sharp minima and saddle points
- Acts as **implicit regularization** ([Section 7.1](../chapter-07-regularization/section-01-regularization-strategies.md))
- Interacts with batch size: smaller batches = more noise

---

## Batch Size and Generalization

| Batch size | Optimization | Generalization |
|------------|--------------|----------------|
| Small | Noisy gradients, slow per-epoch | Often better generalization |
| Large | Accurate gradients, fast on GPU | May need LR scaling; sharper minima |

**Linear scaling rule** (Goyal et al.): when multiplying batch size by $k$, multiply learning rate by $k$ to maintain optimization dynamics - but generalization may still differ.

---

## Surrogate Losses

Optimization minimizes a **surrogate** loss (cross-entropy, hinge) that may differ from the deployment metric (F1, BLEU, human preference):

$$
\theta^* = \arg\min_\theta \sum_i L_{\text{surrogate}}^{(i)}(\theta) \quad \neq \quad \arg\max_\theta \; \text{Metric}(\theta)
$$
> **Readable form:** Best parameters for cross-entropy are not necessarily best for F1 score.

Post-hoc threshold tuning, calibration, and metric-aware training (direct policy optimization) address this mismatch.

---

## Train, Validation, Test Discipline

```
Training set    →  optimize θ via SGD
Validation set  →  tune hyperparameters, early stopping
Test set        →  final unbiased estimate (touch once)
```

Optimizing on the validation set **is** a form of overfitting - limit the number of validation-driven iterations or use nested cross-validation for research.

---

## Computational Budget as a Constraint

In practice, learning is also constrained by **compute**:

- Fixed GPU hours → choose model size vs training duration
- Larger models may need more optimization steps to converge
- Hyperparameter search consumes the same budget as training

Goodfellow emphasizes that **practical learning** balances statistical, optimization, and computational objectives.

---

## Connection to Chapter 07

Regularization techniques do not change $J(\theta)$'s minimum location alone - they change **which solutions are preferred**:

$$
\min_\theta J(\theta) + \alpha \Omega(\theta)
$$
> **Readable form:** Training minimizes empirical objective plus a regularization penalty weighted by alpha.

The optimizer finds low values of the **regularized** objective; generalization depends on $\alpha$, data, and implicit biases of SGD.

---

## PyTorch: Monitoring Both Objectives

```python
def train_epoch(model, loader, optimizer, criterion):
  model.train()
  total_loss = 0.0
  for x, y in loader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    total_loss += loss.item() * x.size(0)
  return total_loss / len(loader.dataset)

# After each epoch:
train_loss = train_epoch(model, train_loader, optimizer, criterion)
val_loss = evaluate(model, val_loader, criterion)
print(f"train={train_loss:.4f} val={val_loss:.4f} gap={val_loss-train_loss:.4f}")
```

A shrinking train loss with rising val loss signals a **learning** problem, not an optimization failure.

---

## Key Takeaways

1. Optimization minimizes **training loss**; learning requires **generalization** to new data.
2. The **generalization gap** separates empirical risk from true risk.
3. SGD noise and batch size affect both optimization speed and implicit regularization.
4. Low training loss with poor validation indicates **overfitting**, not optimizer failure.
5. Surrogate losses may not align with deployment metrics - validate accordingly.

---

## Reflection Questions

1. Can you achieve zero training loss and still fail to learn? Give an example.
2. Why might a smaller batch size improve generalization despite noisier gradients?
3. How does early stopping relate to the distinction between learning and optimization?
4. When is it appropriate to train longer vs add regularization?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 8.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Zhang, C., et al. (2017). Understanding deep learning requires rethinking generalization. *ICLR*.
- Course 3 - [Chapter 07: Regularization](../chapter-07-regularization/README.md)

---

**Next:** [Section 8.2 - Challenges in Neural Network Optimization](./section-02-challenges-in-neural-network-optimization.md)
