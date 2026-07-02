# Section 7.5: Early Stopping

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 7.8  
> **Prerequisites:** [Section 7.4](./section-04-noise-robustness.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Implicit Regularization Through Time

**Early stopping** halts training when validation performance stops improving - before the model fully memorizes the training set. Unlike L2 or dropout, it adds no term to the loss function. Instead, it limits how far optimization travels into high-capacity regions of parameter space.

Goodfellow classifies early stopping as **implicit regularization**: the training procedure itself constrains the solution. The effective number of training iterations becomes a hyperparameter controlling model complexity.

---

## The Validation Curve

During training, two curves typically diverge:

| Phase | Training loss | Validation loss |
|-------|---------------|-----------------|
| Early | Decreases rapidly | Decreases rapidly |
| Middle | Continues decreasing | Plateaus or rises |
| Late | Near zero | Increases (overfitting) |

**Early stopping** saves the parameters at the validation minimum and terminates when validation loss fails to improve for `patience` epochs.

```
Epoch 1-20:   both losses fall     → keep training
Epoch 21-40:  train ↓, val flat    → watch closely
Epoch 41+:    train ↓, val ↑       → stop; restore best checkpoint
```

The best checkpoint is not the final one - it is the snapshot with lowest validation error.

---

## Formal View: Early Stopping as L2 Approximation

For a quadratic loss near a minimum, Bishop (1995) and Goodfellow show that stopping gradient descent after $T$ steps approximates a solution with **L2-like** penalty. In simplified linear regression:

$$
\theta_T \approx \arg\min_\theta \; L_{\text{train}}(\theta) \quad \text{with} \quad \|\theta\|_2^2 \lesssim T \cdot \eta
$$
> **Readable form:** Parameters after T gradient steps with learning rate eta tend to have bounded norm - similar to weight decay with strength inversely related to T.

The connection is approximate but explains why early stopping and L2 often produce similar effects. Combining both can over-regularize; tune them jointly on validation data.

---

## Algorithm

1. Split data: training set, **validation set** (never used for gradients).
2. Initialize parameters $\theta_0$.
3. For each epoch $t = 1, 2, \ldots$:
   - Update $\theta_t$ using training batches.
   - Evaluate validation loss $L_{\text{val}}(\theta_t)$.
   - If $L_{\text{val}}(\theta_t) < L_{\text{val}}(\theta_{t^*})$: save $\theta_{t^*} \leftarrow \theta_t$.
   - If no improvement for `patience` epochs: **stop** and return $\theta_{t^*}$.

**Patience** trades off noise tolerance vs responsiveness:

| Patience | Behavior |
|----------|----------|
| Low (1-3) | Stops quickly; may quit during temporary validation noise |
| Medium (5-10) | Standard for image classification |
| High (20+) | Allows long plateaus; risk of overfitting before stop |

---

## Checkpointing Best Practices

Always persist the **best** model weights, not the last:

```python
import copy
import torch

class EarlyStopping:
  def __init__(self, patience=7, min_delta=0.0):
    self.patience = patience
    self.min_delta = min_delta
    self.best_loss = float('inf')
    self.counter = 0
    self.best_state = None

  def step(self, val_loss, model):
    if val_loss < self.best_loss - self.min_delta:
      self.best_loss = val_loss
      self.counter = 0
      self.best_state = copy.deepcopy(model.state_dict())
      return False  # continue training
    self.counter += 1
    return self.counter >= self.patience  # signal stop

  def restore_best(self, model):
    if self.best_state is not None:
      model.load_state_dict(self.best_state)
```

PyTorch Lightning and Keras `EarlyStopping` callbacks implement this pattern. Set `restore_best_weights=True` in Keras.

---

## Learning Rate Interaction

Early stopping interacts strongly with **learning rate schedules**:

- **Fixed LR:** Validation often rises late as the model fine-tunes noise.
- **Step decay / cosine:** Validation may improve longer; patience can be higher.
- **Warm restarts:** Each restart resets optimization; track best checkpoint across cycles.

If validation plateaus early, try **increasing capacity** or **reducing regularization** before extending training indefinitely.

---

## Train vs Validation Split Considerations

| Concern | Guidance |
|---------|----------|
| Split size | 10-20% of training data for validation; stratify for classification |
| Data scarcity | Use k-fold cross-validation; early stop per fold |
| Augmentation | Apply only to training batches, never validation |
| Leakage | Validation must not influence preprocessing fit on full dataset |

For hyperparameter search across many trials, reserve a **held-out test set** untouched until final evaluation.

---

## When Early Stopping Excels

- **Small to medium datasets** where overfitting appears within dozens of epochs
- **Transfer learning** fine-tuning: stop when validation on target domain plateaus
- **Quick experiments** without tuning L2 coefficients
- **Ensemble-free** single-model deployment

---

## When to Prefer Alternatives

| Situation | Better approach |
|-----------|-----------------|
| Massive data, long training | L2, dropout; validation curve may never rise |
| Need calibrated probabilities | Label smoothing + L2; early stop alone may underfit |
| Distributed training with restarts | Explicit regularization + LR schedule |
| Bayesian uncertainty | Variational methods, not just checkpointing |

---

## Monitoring Multiple Metrics

Do not early-stop solely on loss if your deployment metric differs:

$$
\text{score}^* = \arg\max_{\theta_t} \; \text{F1}(\theta_t) \quad \text{or} \quad \text{AUC}(\theta_t)
$$
> **Readable form:** Save the checkpoint that maximizes your real-world metric, not necessarily lowest cross-entropy.

For imbalanced classification, validation **accuracy** can mislead while **F1** or **AUC** better reflects utility.

---

## PyTorch Training Loop Example

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def train_with_early_stopping(model, train_loader, val_loader,
                              epochs=100, lr=1e-3, patience=10):
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)
  criterion = nn.CrossEntropyLoss()
  stopper = EarlyStopping(patience=patience)

  for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
      optimizer.zero_grad()
      loss = criterion(model(x), y)
      loss.backward()
      optimizer.step()

    model.eval()
    val_loss = 0.0
    n = 0
    with torch.no_grad():
      for x, y in val_loader:
        val_loss += criterion(model(x), y).item() * x.size(0)
        n += x.size(0)
    val_loss /= n

    print(f"Epoch {epoch+1}: val_loss={val_loss:.4f}")
    if stopper.step(val_loss, model):
      print(f"Early stop at epoch {epoch+1}")
      break

  stopper.restore_best(model)
  return model
```

---

## Combining with Other Regularizers

| Combination | Notes |
|-------------|-------|
| Early stop + L2 | Common; reduce L2 if validation underfits |
| Early stop + dropout | Dropout slows convergence; may need more epochs before stop |
| Early stop + augmentation | Augmentation often delays overfitting; extends useful training |
| Early stop + data increase | More data shifts overfitting later; revisit patience |

Treat early stopping as one knob in a regularization portfolio - not a substitute for clean data or sound architecture.

---

## Connection to Chapter 08

Learning rate schedules ([Section 8.8](../chapter-08-optimization/section-08-optimization-strategies.md)) and optimizer choice affect how quickly validation deteriorates. A well-tuned optimizer may train longer before overfitting, changing the optimal stopping point.

---

## Key Takeaways

1. Early stopping is **implicit regularization** - it limits optimization depth rather than adding a penalty term.
2. Always restore **best validation checkpoint**, not final weights.
3. Patience and `min_delta` are hyperparameters; tune on validation performance.
4. Early stopping approximates **L2 weight decay** in simplified settings but is not identical.
5. Monitor metrics aligned with deployment goals, not only training loss.

---

## Reflection Questions

1. Why is the validation set never used for gradient updates during early stopping?
2. If training and validation loss both decrease for 200 epochs, should you still use early stopping?
3. How does increasing model capacity affect the optimal stopping epoch?
4. Can early stopping cause underfitting? How would you diagnose it?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 7.8. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Prechelt, L. (1998). Early stopping - but when? In *Neural Networks: Tricks of the Trade*.
- Course 3 - [Chapter 08: Optimization](../chapter-08-optimization/README.md)

---

**Next:** [Section 7.6 - Dropout](./section-06-dropout.md)
