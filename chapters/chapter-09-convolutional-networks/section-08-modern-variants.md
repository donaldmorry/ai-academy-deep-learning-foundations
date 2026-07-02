# Section 9.8: Modern Variants

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.5  
> **Prerequisites:** [Section 9.7](./section-07-large-scale-cnn-training.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Beyond Standard Convolution

Section 9.5 documents practical variants of the basic convolution function used in modern neural networks. Goodfellow emphasizes that "convolution" in deep learning usually means **parallel multi-channel cross-correlation** with optional stride, padding, and grouping — not the pure mathematical operation from signal processing.

This section covers **Inception chapters**, **depthwise separable convolution**, and **efficient architecture design** — the building blocks behind MobileNet, EfficientNet, and multi-scale feature extraction.

---

## Parallel Convolutions per Layer

A single kernel detects one feature type. Real layers run **many convolutions in parallel** — each output channel is a different learned filter:

$$
Z_{i,j,k} = \sum_{l,m,n} V_{l,\,j+m-1,\,k+n-1}\, K_{i,l,m,n} + b_i
$$
> **Readable form:** Output channel $i$ = convolution of all input channels with kernel $K_i$.

Tensor layout: input $(C_{\text{in}}, H, W)$, kernels $(C_{\text{out}}, C_{\text{in}}, k, k)$, output $(C_{\text{out}}, H', W')$.

---

## Strided Convolution

**Stride** $s$ skips kernel positions to reduce output size without a separate pooling layer:

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1
$$
> **Readable form:** The operation slides a local window over the input and computes a feature value for each output location.

Strided conv learns the downsampling transformation; max pool uses a fixed max operation. Modern architectures often prefer learned strided conv in the stem and between blocks.

---

## Padding Variants

| Type | Description |
|------|-------------|
| Zero padding | Pad with zeros — most common |
| Same padding | Output size matches input (stride 1) |
| Valid padding | No padding — output shrinks |

**Implicit zero padding** outside image boundaries means edge pixels receive asymmetric kernel coverage — a subtle effect at image borders.

---

## Inception Chapter (Szegedy et al.)

**Inception** runs multiple filter sizes **in parallel** on the same input, then concatenates outputs along the channel axis:

```
Input ─┬→ 1×1 conv ─────────────────┐
       ├→ 1×1 conv → 3×3 conv ──────┼→ concat → output
       ├→ 1×1 conv → 5×5 conv ──────┤
       └→ 3×3 maxpool → 1×1 conv ──┘
```

**Motivation:** Different object scales need different receptive fields. Rather than choosing one kernel size, Inception computes multi-scale features simultaneously.

**1×1 bottleneck conv** reduces channel count before expensive 3×3 and 5×5 convs — controlling parameter explosion:

$$
\text{params saved} \propto C_{\text{reduced}} / C_{\text{original}}
$$
> **Readable form:** The operation slides a local window over the input and computes a feature value for each output location.

Inception v3/v4 refined this with factorized convolutions (e.g., $5 \times 5$ replaced by two $3 \times 3$).

---

## Depthwise Separable Convolution

Standard conv mixes spatial and channel information in one operation. **Depthwise separable** splits this into two steps:

**Step 1 — Depthwise conv:** one $k \times k$ kernel **per input channel** (no cross-channel mixing):

$$
\hat{V}_{c,i,j} = \sum_{m,n} V_{c,\,i+m,\,j+n}\, K^{\text{dw}}_{c,m,n}
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

**Step 2 — Pointwise conv:** $1 \times 1$ conv mixes channels:

$$
Z_{i,j,k} = \sum_c \hat{V}_{c,j,k}\, K^{\text{pw}}_{i,c,1,1}
$$
> **Readable form:** Depthwise = per-channel spatial filtering; pointwise = channel mixing.

**Parameter reduction:**

| Operation | Params |
|-----------|--------|
| Standard $k \times k$, $C_{\text{in}} \to C_{\text{out}}$ | $C_{\text{out}} \cdot C_{\text{in}} \cdot k^2$ |
| Depthwise separable | $C_{\text{in}} \cdot k^2 + C_{\text{out}} \cdot C_{\text{in}}$ |

For $C_{\text{in}} = C_{\text{out}} = 256$, $k = 3$: standard needs $589{,}824$ params; separable needs $6{,}400$ — roughly $k^2$ reduction factor.

---

## MobileNet and EfficientNet

**MobileNet** (Howard et al.) stacks depthwise separable blocks for mobile/edge deployment — accuracy traded for latency.

**EfficientNet** (Tan & Le) systematically scales depth, width, and resolution with compound coefficient $\phi$:

$$
\text{depth} = \alpha^\phi,\quad \text{width} = \beta^\phi,\quad \text{resolution} = \gamma^\phi
$$
> **Readable form:** Balance network depth, channel width, and input image size — don't scale only one dimension.

Goodfellow's text predates EfficientNet, but the principle aligns with Section 9.5's emphasis on efficient convolution algorithms and structured design.

---

## NumPy: Depthwise Separable Conv

```python
import numpy as np

def depthwise_conv2d(x, kernels, stride=1):
    """x: (C, H, W), kernels: (C, k, k) — one kernel per channel."""
    C, H, W = x.shape
    k = kernels.shape[1]
    out_h = (H - k) // stride + 1
    out_w = (W - k) // stride + 1
    out = np.zeros((C, out_h, out_w))
    for c in range(C):
        for i in range(out_h):
            for j in range(out_w):
                patch = x[c, i*stride:i*stride+k, j*stride:j*stride+k]
                out[c, i, j] = np.sum(patch * kernels[c])
    return out

def pointwise_conv2d(x, kernels, bias):
    """x: (C_in, H, W), kernels: (C_out, C_in, 1, 1)."""
    C_out, C_in = kernels.shape[0], kernels.shape[1]
    H, W = x.shape[1], x.shape[2]
    out = np.zeros((C_out, H, W))
    for co in range(C_out):
        for ci in range(C_in):
            out[co] += x[ci] * kernels[co, ci, 0, 0]
        out[co] += bias[co]
    return out

def separable_conv2d(x, dw_kernels, pw_kernels, pw_bias):
    dw_out = depthwise_conv2d(x, dw_kernels)
    return pointwise_conv2d(dw_out, pw_kernels, pw_bias)

# Parameter comparison
C_in, C_out, k = 256, 256, 3
std_params = C_out * C_in * k * k
sep_params = C_in * k * k + C_out * C_in
print(f"Standard 3×3: {std_params:,} params")
print(f"Separable:    {sep_params:,} params")
print(f"Reduction:    {std_params / sep_params:.1f}×")

# Toy forward pass
x = np.random.randn(3, 8, 8)
dw = np.random.randn(3, 3, 3) * 0.1
pw = np.random.randn(6, 3, 1, 1) * 0.1
pb = np.zeros(6)
y = separable_conv2d(x, dw, pw, pb)
print(f"Separable output shape: {y.shape}")
```

---

## Grouped Convolution

**Grouped conv** (ResNeXt): split $C_{\text{in}}$ channels into $g$ groups; convolve each group independently, then concatenate. Reduces params and compute while maintaining representational power through cardinality (number of parallel paths).

---

## Dilated Convolution

**Dilated (atrous) conv** inserts gaps between kernel elements — expands receptive field without pooling:

$$
\text{effective size} = k + (k-1)(d-1)
$$
> **Readable form:** The operation slides a local window over the input and computes a feature value for each output location.

for dilation rate $d$. Essential for dense prediction (segmentation) where resolution must be preserved.

---

## Choosing a Variant

| Constraint | Recommended variant |
|------------|----------------------|
| Maximum accuracy, server GPU | Standard conv + Inception/ResNet |
| Mobile / edge latency | Depthwise separable (MobileNet) |
| Multi-scale objects | Inception-style parallel branches |
| Dense prediction | Dilated conv, avoid pooling |
| Limited data | Smaller efficient net + transfer learning |

---

## Common Mistakes

1. **Using MobileNet on tasks needing fine spatial detail** — separable conv is efficient but less expressive per parameter.
2. **Inception without 1×1 bottlenecks** — parameter count explodes.
3. **Ignoring FLOPs when comparing architectures** — param count alone misleads.
4. **Wrong grouped conv channel divisibility** — $C_{\text{in}}$ and $C_{\text{out}}$ must be divisible by group count.
5. **Dilated conv gridding artifacts** — stacking dilated layers with common rates creates sparse coverage.

---

## Key Takeaways

1. Real conv layers run parallel multi-channel cross-correlations with stride and padding.
2. Inception chapters capture multi-scale features via parallel filter sizes + concatenation.
3. Depthwise separable conv splits spatial and channel mixing — ~$k^2$ fewer params.
4. Efficient architectures balance depth, width, and resolution — not just one axis.
5. Variant choice depends on accuracy target, latency budget, and task structure.

---

## Reflection Questions

1. Why does Inception use 1×1 conv before 3×3 and 5×5 branches?
2. What is the parameter ratio between standard and depthwise separable 3×3 conv (256→256)?
3. When would dilated convolution replace pooling in a segmentation encoder?
4. How does grouped convolution relate to ResNeXt cardinality?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Szegedy, C., et al. (2015). Going deeper with convolutions (Inception). *CVPR*.
- Howard, A., et al. (2017). MobileNets. *arXiv*.
- Tan, M., & Le, Q. (2019). EfficientNet. *ICML*.
- [GLOSSARY.md](../../GLOSSARY.md)

---

**Previous:** [Section 9.7 - Large-Scale CNN Training](./section-07-large-scale-cnn-training.md)  
**Next:** [Section 9.9 - Transfer Learning](./section-09-transfer-learning.md)



