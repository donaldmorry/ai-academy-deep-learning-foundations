# Section 8.8: Optimization Strategies

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.6-8.8  
> **Prerequisites:** [Section 8.7](./section-07-batch-normalization.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Beyond the Optimizer

Choosing SGD or Adam is only the start. **Learning rate schedules**, **gradient clipping**, **second-order method awareness**, and **hyperparameter search** determine whether training succeeds in practice. Goodfellow's closing optimization chapters assemble these strategies into a coherent workflow.

---

## Learning Rate Schedules

Fixed learning rates rarely optimal for entire training. **Schedules** reduce $\eta$ as training progresses.

### Step Decay

Reduce LR by factor $\gamma$ every $T$ epochs:

$$
\eta_t = \eta_0 \cdot \gamma^{\lfloor t / T \rfloor}
$$
> **Readable form:** Learning rate drops by gamma every T epochs - classic for SGD on ImageNet.

```python
scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                            step_size=30, gamma=0.1)
```

### Cosine Annealing

Smooth decay to near zero:

$$
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{t\pi}{T}\right)
$$
> **Readable form:** Learning rate follows a cosine curve from max to min over T steps.

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
```

### Warmup

Linear increase for first $T_w$ steps, then schedule:

$$
\eta_t = \eta_{\max} \cdot \frac{t}{T_w} \quad \text{for } t < T_w
$$
> **Readable form:** Start from near-zero LR and ramp up - stabilizes large-batch and Transformer training.

Combine warmup + cosine for modern LLM training.

### ReduceLROnPlateau

Reduce LR when validation metric stalls:

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
  optimizer, mode='min', factor=0.5, patience=5)
# Call with: scheduler.step(val_loss)
```

---

## Schedule Selection Guide

| Scenario | Schedule |
|----------|----------|
| ImageNet ResNet | Step decay (30, 60, 90 epochs) |
| Transformer pretraining | Warmup + cosine |
| Fine-tuning | Low constant LR or short cosine |
| Unknown | ReduceLROnPlateau on val loss |

---

## Gradient Clipping

Prevent **exploding gradients** by capping norm before the update:

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\left(1, \frac{\tau}{\|\mathbf{g}\|_2}\right)
$$
> **Readable form:** If gradient norm exceeds threshold tau, scale it down to tau.

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# or per-value:
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)
```

**Essential** for RNNs, Transformers, and GANs. Optional but safe for CNNs.

---

## Second-Order Methods Preview

**Newton's method** uses Hessian $\mathbf{H}$:

$$
\theta_{t+1} = \theta_t - \mathbf{H}^{-1} \nabla J(\theta_t)
$$
> **Readable form:** Newton step uses curvature (Hessian inverse) to rescale gradient - converges fast near minima.

| Method | Curvature | Scalability |
|--------|-----------|-------------|
| Newton | Full Hessian $O(n^2)$ | Impractical for deep nets |
| L-BFGS | Quasi-Newton approximation | Small models, full-batch |
| Natural gradient | Fisher information | Research (policy gradients) |
| K-FAC | Block-diagonal Fisher | Medium-scale research |

Goodfellow concludes: **first-order methods dominate** deep learning due to $n \sim 10^8$+ parameters. Second-order insights inform preconditioning (Adam's diagonal approximation) but full Hessians are infeasible.

**L-BFGS** occasionally useful for small autoencoders or when full-batch training is affordable.

---

## Hyperparameter Search

### Manual Tuning

Start with published defaults for your architecture. Adjust in order:

1. Learning rate (most important)
2. Batch size
3. Weight decay
4. Architecture width/depth
5. Data augmentation strength

### Random Search

Bergstra & Bengio (2012): sample hyperparameters uniformly from log-scales:

```python
import random, math

configs = []
for _ in range(20):
  configs.append({
    'lr': 10 ** random.uniform(-5, -2),
    'weight_decay': 10 ** random.uniform(-6, -3),
    'dropout': random.uniform(0.1, 0.5),
  })
```

Random search explores the space more efficiently than grid search in high dimensions.

### Bayesian Optimization Preview

Model validation loss as a function of hyperparameters; sample next config where improvement is likely (Gaussian processes, TPE). Tools: Optuna, Ray Tune, Weights & Biases Sweeps.

Expensive per trial - use for final tuning after random search narrows the range.

---

## Coordinate Descent for Hyperparameters

Optimize one hyperparameter at a time while holding others fixed. Fast but misses interactions (LR and batch size interact strongly). Good for coarse adjustment only.

---

## Line Search

Find optimal step size along gradient direction each step. Too expensive for mini-batch deep learning - replaced by fixed or scheduled LR.

---

## Monitoring and Debugging

Log per epoch:

| Metric | Purpose |
|--------|---------|
| Train / val loss | Overfitting detection |
| Learning rate | Verify schedule |
| Gradient norm | Exploding/vanishing |
| Weight norm | L2 / instability |
| Throughput (samples/sec) | Hardware utilization |

```python
for name, param in model.named_parameters():
  if param.grad is not None:
    print(f"{name}: grad_norm={param.grad.norm():.4f}")
```

---

## Mixed Precision Training Preview

FP16 forward/backward with FP32 master weights - 2× speedup on modern GPUs. `torch.cuda.amp.autocast()` and `GradScaler` handle loss scaling to prevent underflow.

---

## Complete Training Recipe

```python
import torch
from torch.cuda.amp import autocast, GradScaler

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
  optimizer, max_lr=3e-4, total_steps=len(loader)*epochs)
scaler = GradScaler()

for epoch in range(epochs):
  model.train()
  for x, y in loader:
    optimizer.zero_grad()
    with autocast():
      loss = criterion(model(x), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
```

Combines: AdamW, mixed precision, gradient clipping, per-step LR schedule.

---

## Optimization Checklist

Before declaring failure:

- [ ] LR swept over 3+ orders of magnitude
- [ ] Initialization verified (He/Xavier)
- [ ] Batch norm train/eval modes correct
- [ ] Gradient clipping tried for recurrent/deep models
- [ ] LR schedule applied (not fixed $\eta$ for 200 epochs)
- [ ] Weight decay tuned separately from LR
- [ ] Overfit single batch test passed ([Section 11.5](../chapter-11-practical-methodology/section-05-debugging-strategies.md))

---

## Connection to Chapter 11

Systematic hyperparameter search and debugging belong to [Chapter 11 - Practical Methodology](../chapter-11-practical-methodology/README.md). Optimization provides the tools; methodology provides the discipline to use them.

---

## Key Takeaways

1. **LR schedules** (step, cosine, warmup) are essential - rarely use fixed LR for full training.
2. **Gradient clipping** prevents exploding gradients in RNNs and Transformers.
3. **Second-order methods** (Newton, L-BFGS) do not scale to modern deep networks.
4. **Random search** beats grid search for hyperparameter tuning.
5. Combine optimizer + schedule + clipping + monitoring into a reproducible recipe.

---

## Reflection Questions

1. Why is cosine annealing preferred over step decay for some Transformer trainings?
2. When is gradient clipping harmful rather than helpful?
3. Why doesn't deep learning use Newton's method despite faster local convergence?
4. How many hyperparameter trials justify switching from random to Bayesian search?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 8.6-8.8. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Loshchilov, I., & Hutter, F. (2016). SGDR: Stochastic gradient descent with warm restarts. *ICLR*.
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*.

---

**Next:** [Section 8.10 - Hyperparameter Optimization](./section-10-hyperparameter-optimization.md)



