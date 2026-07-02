# Section 8.4: Momentum and Nesterov Accelerated Gradient

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.3.2  
> **Prerequisites:** [Section 8.3](./section-03-basic-algorithms.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Motivation: Oscillation in Ravines

Plain SGD updates perpendicular to contour lines. In **narrow valleys**, this causes zigzag oscillation - slow progress along the valley floor. **Momentum** accumulates a velocity vector that smooths oscillations and accelerates consistent directions.

---

## Classical Momentum (Polyak, 1964)

Maintain velocity $\mathbf{v}$ and parameters $\theta$:

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla_\theta J(\theta_t)
$$

$$
\theta_{t+1} = \theta_t - \eta \mathbf{v}_{t+1}
$$
> **Readable form:** Velocity = beta times old velocity plus gradient. Parameters = old parameters minus learning rate times new velocity.

$\beta \in [0, 1)$ - typical value **0.9**. Higher $\beta$ = more smoothing, longer memory of past gradients.

Physical analogy: a ball rolling downhill accumulates speed; friction ($1-\beta$) prevents infinite acceleration.

---

## Effect on Optimization

| Without momentum | With momentum |
|------------------|---------------|
| Zigzags in ravines | Averages opposing oscillations |
| Slow on plateaus | Velocity builds in consistent direction |
| Sensitive to LR noise | Smoother loss curves |

Momentum does **not** change the stationary points - only the path to reach them.

---

## Nesterov Accelerated Gradient (NAG)

**Look-ahead** momentum: evaluate gradient at the **anticipated** position:

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla_\theta J(\theta_t - \eta \beta \mathbf{v}_t)
$$

$$
\theta_{t+1} = \theta_t - \eta \mathbf{v}_{t+1}
$$
> **Readable form:** Compute gradient where momentum would take us next, not at the current point.

NAG **corrects** before overshooting, especially near steep curvature. Often converges faster than classical momentum on convex problems.

---

## PyTorch: SGD with Momentum

```python
import torch.optim as optim

# Classical momentum
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Nesterov momentum
optimizer_nag = optim.SGD(model.parameters(), lr=0.01,
                          momentum=0.9, nesterov=True)
```

Both use the same API - only `nesterov=True` changes the update rule.

---

## Momentum as Exponential Moving Average

Expand the velocity recurrence:

$$
\mathbf{v}_t = \sum_{i=0}^{t-1} \beta^{i} \nabla J(\theta_{t-i})
$$
> **Readable form:** Current velocity is an exponentially weighted sum of past gradients - recent gradients dominate.

Effective memory length $\approx 1/(1-\beta)$ steps. For $\beta=0.9$, roughly 10 steps of history.

---

## Choosing $\beta$ and $\eta$

| $\beta$ | Effect |
|---------|--------|
| 0.0 | Reduces to vanilla SGD |
| 0.9 | Standard default |
| 0.99 | Very smooth; may overshoot |

Tune $\eta$ and $\beta$ jointly on validation loss. Higher $\beta$ often permits slightly higher $\eta$.

---

## Momentum vs Adam

| Aspect | SGD + Momentum | Adam |
|--------|----------------|------|
| Per-parameter LR | Single $\eta$ | Adaptive per weight |
| Memory | One velocity per param | First + second moment |
| Tuning | LR schedule critical | Often works out-of-box |
| Generalization (vision) | Often superior with tuning | Faster start, may need WD |

Many ImageNet pipelines: **SGD + momentum + step decay** after initial Adam exploration.

---

## When Momentum Helps Most

- **Ill-conditioned** loss landscapes (ravines)
- **CNN** training with tuned LR schedules
- **Fine-tuning** pretrained models with careful LR

Less critical when batch normalization ([Section 8.7](./section-07-batch-normalization.md)) stabilizes layer scales.

---

## Momentum and Weight Decay Interaction

PyTorch `SGD(weight_decay=λ)` applies L2 penalty. With momentum, decoupled weight decay (**AdamW** style) behaves differently from L2 in the gradient - prefer explicit `weight_decay` argument over adding L2 to loss for Adam; for SGD both are common.

---

## Visualization (Conceptual)

```
SGD path:     ∿∿∿∿∿∿∿  (zigzag)
Momentum path: ───────→  (smoothed toward minimum)
NAG path:      ─────→    (corrects before overshoot)
```

---

## SGD + Momentum Training Loop

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1,
                            momentum=0.9, nesterov=True,
                            weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                            step_size=30, gamma=0.1)

for epoch in range(90):
  for x, y in train_loader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
  scheduler.step()
```

Combine momentum with **learning rate schedules** ([Section 8.8](./section-08-optimization-strategies.md)) for best results.

---

## Theoretical Convergence

For convex, $L$-smooth functions, NAG achieves $O(1/t^2)$ convergence vs $O(1/t)$ for GD. Deep networks are non-convex - theory provides intuition, not guarantees.

---

## Heavy Ball vs Nesterov

**Heavy ball** momentum (standard PyTorch `momentum=0.9`) is simpler and widely effective. Nesterov adds look-ahead with modest practical gains on some tasks. Try both in hyperparameter search.

---

## Connection to Physics

Momentum mirrors damped dynamics:

$$
m \ddot{\theta} = -\nabla J - \gamma \dot{\theta}
$$
> **Readable form:** This derivative measures local sensitivity: a larger magnitude means the output changes more for a small input change.

Discretizing with $\beta = 1 - \gamma \eta$ recovers the momentum update. This intuition helps tune $\beta$ - too little damping (high $\beta$) causes oscillation; too much slows progress.

---

## Key Takeaways

1. **Momentum** accumulates velocity to damp oscillations and accelerate through ravines.
2. **Nesterov** evaluates gradients at the look-ahead position for faster correction.
3. Default $\beta = 0.9$; tune jointly with learning rate.
4. SGD + momentum + LR schedule remains strong for vision tasks.
5. Momentum is an exponential moving average of past gradients.

---

## Reflection Questions

1. Why does momentum reduce zigzagging in narrow valleys?
2. How does Nesterov differ from classical momentum in one sentence?
3. What happens as $\beta \to 1$?
4. Why might Adam be preferred over SGD+momentum for Transformers?

## Optimizer Sanity Check

Run the same model with momentum values 0, 0.9, and 0.99 while holding the learning rate fixed. The useful comparison is not just final loss; inspect whether the trajectory oscillates, stalls, or accelerates through shallow directions.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 8.3.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Sutskever, I., et al. (2013). On the importance of initialization and momentum in deep learning. *ICML*.
- Nesterov, Y. (1983). A method for unconstrained convex minimization.

---

**Next:** [Section 8.5 - Parameter Initialization](./section-05-parameter-initialization.md)
