# Section 8.6: Adaptive Learning Rates

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.5  
> **Prerequisites:** [Section 8.5](./section-05-parameter-initialization.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Per-Parameter Learning Rates

Vanilla SGD uses one learning rate $\eta$ for all parameters. **Adaptive methods** scale each parameter's update by its historical gradient magnitude - large-gradient parameters get smaller effective steps, small-gradient parameters get larger ones.

Goodfellow covers AdaGrad, RMSprop, Adam, and the modern **AdamW** variant that correctly decouples weight decay.

---

## AdaGrad

Accumulate **squared gradients**:

$$
\mathbf{G}_t = \mathbf{G}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t
$$

$$
\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\mathbf{G}_t} + \epsilon} \odot \mathbf{g}_t
$$
> **Readable form:** Running sum of squared gradients scales down the learning rate per parameter. Parameters with large historical gradients get smaller updates.

**Pros:** Automatic annealing; good for sparse gradients (NLP embeddings).  
**Cons:** $\mathbf{G}_t$ grows monotonically - learning rate → 0, training stalls.

---

## RMSprop

Exponential moving average instead of sum - fixes AdaGrad's decay problem:

$$
\mathbf{v}_t = \beta \mathbf{v}_{t-1} + (1-\beta) \mathbf{g}_t \odot \mathbf{g}_t
$$

$$
\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\mathbf{v}_t} + \epsilon} \odot \mathbf{g}_t
$$
> **Readable form:** Exponentially weighted average of squared gradients - old gradients fade, preventing LR collapse.

Default $\beta = 0.9$. Hinton's RMSprop remains popular for RNNs.

---

## Adam (Adaptive Moment Estimation)

Combines **momentum** (first moment) and **RMSprop** (second moment):

$$
\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1) \mathbf{g}_t
$$
> **Readable form:** Adam's first moment is an exponential moving average of recent gradients.

$$
\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2) \mathbf{g}_t \odot \mathbf{g}_t
$$
> **Readable form:** Adam's second moment is an exponential moving average of squared gradients.

**Bias correction** (critical early in training):

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}
$$

$$
\theta_{t+1} = \theta_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
$$
> **Readable form:** Adam uses bias-corrected moving averages of gradients and squared gradients to scale each parameter's update.

**Defaults:** $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.

---

## Why Bias Correction Matters

$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ biases early estimates toward zero. Correction $1/(1-\beta^t) \to 1$ as $t$ grows. Without it, first hundred steps use effective LR much smaller than intended.

---

## Adam in PyTorch

```python
import torch.optim as optim

optimizer = optim.Adam(model.parameters(), lr=1e-3,
                       betas=(0.9, 0.999), eps=1e-8,
                       weight_decay=0.0)  # see AdamW below
```

Adam is the **default first try** for Transformers, GANs, and many research prototypes.

---

## AdamW: Decoupled Weight Decay

Loshchilov & Hutter (2017) showed that adding L2 to the loss with Adam does **not** equal weight decay. **AdamW** applies decay directly:

$$
\theta_{t+1} = \theta_t - \eta \left( \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda \theta_t \right)
$$
> **Readable form:** Adam update plus separate weight decay term - not equivalent to L2 regularization in the Adam gradient.

```python
optimizer = optim.AdamW(model.parameters(), lr=1e-3,
                        weight_decay=0.01)
```

**Use AdamW** for Transformers and modern architectures - not Adam with `weight_decay`.

---

## Algorithm Comparison

| Method | First moment | Second moment | Bias correction | Weight decay |
|--------|-------------|---------------|-----------------|--------------|
| SGD | - | - | - | L2 in grad |
| AdaGrad | - | Sum of $g^2$ | - | L2 in grad |
| RMSprop | - | EMA of $g^2$ | - | L2 in grad |
| Adam | EMA of $g$ | EMA of $g^2$ | Yes | L2 conflated |
| AdamW | EMA of $g$ | EMA of $g^2$ | Yes | Decoupled $\lambda$ |

---

## When to Use Which Optimizer

| Task | Recommendation |
|------|----------------|
| Transformer / LLM | AdamW, lr ~1e-4 to 3e-4 |
| CNN from scratch | SGD+momentum+schedule or Adam |
| Fine-tuning pretrained | AdamW, lower LR |
| RNN / LSTM | Adam or RMSprop |
| Small MLP experiments | Adam (fast convergence) |

---

## Adam Criticisms

Wilson et al. (2017) argue Adam can **generalize worse** than tuned SGD on some vision tasks. Practical response:

- Use Adam for rapid prototyping
- Switch to SGD+momentum for final ImageNet runs if needed
- Always tune **weight decay** separately with AdamW

---

## Learning Rate for Adam

Adam's adaptive scaling means default $\eta = 10^{-3}$ often works. Still sweep:

- Too high: loss spikes, NaN
- Too low: slow but stable

**Warmup** ([Section 8.8](./section-08-optimization-strategies.md)) especially important for Transformers with AdamW.

---

## AMSGrad Variant

Enforces monotonic increase of second moment estimate to fix Adam convergence issues in theory. `torch.optim.Adam` supports `amsgrad=True` - modest practical gains.

---

## Full Training Example

```python
model = MyTransformer()
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

for epoch in range(100):
  for batch in loader:
    optimizer.zero_grad()
    loss = compute_loss(model, batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
  scheduler.step()
```

---

## Sparse Gradients and AdaGrad

Embedding layers in NLP receive sparse updates - only looked-up rows get gradients. AdaGrad's per-parameter scaling benefits rare features. PyTorch `SparseAdam` handles this; dense Adam on embeddings still works at moderate vocabulary sizes.

---

## Memory Overhead

Adam stores **two** extra buffers per parameter ($\mathbf{m}$ and $\mathbf{v}$) - 2× optimizer state memory vs SGD. For billion-parameter models, optimizer state dominates GPU memory (FP32 moments = 8 bytes/param vs 2 bytes for FP16 weights).

---

## Connection to Momentum

Adam's $\mathbf{m}_t$ is momentum; $\mathbf{v}_t$ is adaptive RMSprop denominator. Adam = **momentum + adaptive LR** with bias correction - explaining its robust default performance.

---

## Key Takeaways

1. **AdaGrad** accumulates squared gradients; learning rate vanishes over time.
2. **RMSprop** uses EMA of squared gradients - fixes AdaGrad stagnation.
3. **Adam** combines momentum and RMSprop with **bias correction**.
4. **AdamW** decouples weight decay from the adaptive gradient - use for Transformers.
5. Adaptive methods speed convergence but may need SGD for best vision generalization.

---

## Reflection Questions

1. Why does AdaGrad's learning rate eventually reach zero?
2. What problem does bias correction solve in Adam?
3. Why is AdamW preferred over Adam with weight_decay for BERT fine-tuning?
4. When would RMSprop be chosen over Adam?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 8.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *ICLR*.
- Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization. *ICLR*.

---

**Next:** [Section 8.7 - Batch Normalization](./section-07-batch-normalization.md)


