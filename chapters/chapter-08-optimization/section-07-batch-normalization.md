# Section 8.7: Batch Normalization

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.7.1  
> **Prerequisites:** [Section 8.6](./section-06-adaptive-learning-rates.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Internal Covariate Shift

Training deep networks is hard when each layer's input distribution **changes** as preceding layers update - **internal covariate shift**. Batch normalization (Ioffe & Szegedy, 2015) stabilizes layer inputs by normalizing activations within each mini-batch.

Goodfellow discusses batch norm primarily as an **optimization accelerator**, though it also acts as a mild regularizer.

---

## The Batch Normalization Transform

For activations $\mathbf{x}$ over mini-batch $\mathcal{B}$, compute per-feature mean and variance:

$$
\mu_{\mathcal{B}} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} \mathbf{x}^{(i)}
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

$$
\sigma_{\mathcal{B}}^2 = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} (\mathbf{x}^{(i)} - \mu_{\mathcal{B}})^2
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

Normalize and apply learnable scale and shift:

$$
\hat{\mathbf{x}}^{(i)} = \frac{\mathbf{x}^{(i)} - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}
$$

$$
\mathbf{y}^{(i)} = \gamma \odot \hat{\mathbf{x}}^{(i)} + \beta
$$
> **Readable form:** Normalize each feature to zero mean and unit variance within the batch, then scale by gamma and shift by beta - learnable parameters restore representational power.

$\gamma$ and $\beta$ let the layer recover identity if optimal - normalization is not forced.

---

## Train vs Inference Behavior

| Mode | Statistics source |
|------|-------------------|
| **Training** | Current mini-batch $\mu_{\mathcal{B}}, \sigma_{\mathcal{B}}^2$ |
| **Inference** | **Running averages** $\mu_{\text{run}}, \sigma_{\text{run}}^2$ accumulated during training |

At inference, batch statistics are unavailable (batch size 1) or unreliable. PyTorch `model.eval()` switches to running stats automatically.

```python
import torch.nn as nn

bn = nn.BatchNorm2d(num_features=64, momentum=0.1, eps=1e-5)
# momentum: running_mean = (1-m)*running_mean + m*batch_mean
```

---

## Placement in the Network

Standard **Conv-BN-ReLU** block:

```python
self.block = nn.Sequential(
  nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
  nn.BatchNorm2d(128),
  nn.ReLU(inplace=True),
)
```

**Conv without bias** when followed by batch norm - $\beta$ subsumes the bias role.

Common orderings: Conv→BN→ReLU (most common) or Conv→ReLU→BN. Consistency matters more than dogma.

---

## Effects on Optimization

Batch normalization enables:

1. **Higher learning rates** without divergence
2. **Faster convergence** - smoother loss landscapes
3. **Reduced sensitivity** to initialization ([Section 8.5](./section-05-parameter-initialization.md))
4. **Mild regularization** from batch noise (especially small batches)

Networks train 5-10× faster with batch norm on many vision benchmarks.

---

## Regularization Side Effect

Mini-batch statistics add **noise** - each example's normalization depends on batchmates. Smaller batches = more noise = stronger regularization. This partially explains why very large batches sometimes need extra regularization even with batch norm.

---

## Batch Norm in Fully Connected Layers

`nn.BatchNorm1d(features)` normalizes across the batch dimension for MLPs. Apply after linear layer, before activation.

---

## Layer Normalization Alternative

When batch dimension is small or sequences vary in length, **layer normalization** normalizes across features per example:

$$
\hat{x}_j = \frac{x_j - \mu_{\text{layer}}}{\sigma_{\text{layer}}}
$$
> **Readable form:** Layer norm uses statistics from all features of one example - not across the batch.

Standard in Transformers and RNNs; batch norm dominates CNNs.

---

## Group Normalization

Normalizes within channel groups - works with batch size 1 (video, detection). Useful when batch norm fails due to tiny batches.

---

## Numerical Details

- **$\epsilon$:** prevents division by zero; default $10^{-5}$
- **Momentum for running stats:** PyTorch uses `momentum=0.1` (not SGD momentum) - exponential moving average update rate
- **Affine parameter init:** $\gamma = 1$, $\beta = 0$

---

## Batch Norm and Weight Decay

Apply weight decay to conv/linear weights, **not** to $\gamma, \beta$ of batch norm (common practice). Batch norm parameters have different scale semantics.

---

## Freezing Batch Norm in Fine-Tuning

When fine-tuning with **small batches** on new data:

```python
for m in model.chapters():
  if isinstance(m, nn.BatchNorm2d):
    m.eval()  # freeze running stats
    m.weight.requires_grad = False
    m.bias.requires_grad = False
```

Prevents noisy batch statistics from destabilizing pretrained features.

---

## Sync Batch Normalization

Distributed training averages statistics **across GPUs** so effective batch size for BN matches global batch:

```python
bn = nn.SyncBatchNorm(num_features=64)
```

Essential for large-scale training with small per-GPU batches.

---

## PyTorch Full Example

```python
class ConvBlock(nn.Chapter):
  def __init__(self, in_ch, out_ch):
    super().__init__()
    self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
    self.bn = nn.BatchNorm2d(out_ch)
    self.relu = nn.ReLU(inplace=True)

  def forward(self, x):
    return self.relu(self.bn(self.conv(x)))

model.train()  # BN uses batch stats
# ... training loop ...
model.eval()   # BN uses running stats for validation
```

---

## Common Bugs

| Bug | Symptom |
|-----|---------|
| Forgot `model.eval()` at test | Erratic predictions |
| Batch size 1 in training | BN crashes or unstable |
| Mismatched running stats after loading weights | Accuracy drop |
| BN after softmax | Nonsensical normalization |

---

## Batch Norm in ResNet

Residual blocks place BN before conv in the pre-activation variant (He et al., 2016):

```
x → BN → ReLU → Conv → BN → ReLU → Conv → (+x)
```

Skip connections + batch norm enable 100+ layer training.

---

## Theoretical Debate

Whether "internal covariate shift" is the true explanation remains debated (Santurkar et al., 2018 suggest smoother landscape is primary). Practically, batch norm works - use it in CNNs unless you have a specific reason not to.

---

## Key Takeaways

1. Batch norm normalizes layer inputs per mini-batch with learnable $\gamma, \beta$.
2. **Training** uses batch stats; **inference** uses running averages.
3. Enables higher learning rates and faster, more stable training.
4. Standard placement: Conv (no bias) → BN → ReLU.
5. Use layer norm for Transformers/RNNs; batch norm for CNNs.

---

## Reflection Questions

1. Why can't batch norm use mini-batch statistics at inference with batch size 1?
2. How does batch norm act as a regularizer?
3. Why remove bias from conv layers followed by batch norm?
4. When would you choose layer norm over batch norm?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 8.7.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training. *ICML*.
- Ba, J. L., et al. (2016). Layer normalization. *arXiv*.

---

**Next:** [Section 8.8 - Second-Order Methods](./section-08-second-order-methods.md)



