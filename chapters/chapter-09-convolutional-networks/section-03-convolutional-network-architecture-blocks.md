# Section 9.3: Convolutional Network Architecture Blocks

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.3, 9.5  
> **Prerequisites:** [Section 9.2](./section-02-pooling-and-downsampling.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Building Blocks of a CNN

Modern convolutional networks are assembled from repeatable **chapters**. Goodfellow's Figure 9.7 distinguishes two terminologies:

| "Complex layer" view | "Simple layer" view |
|---------------------|---------------------|
| One conv layer = conv + activation + pool | Each step is its own layer |
| Kernel tensor ↔ one layer | Not every layer has parameters |

In practice, a **Conv-BN-ReLU-Pool** stack is the workhorse block. Understanding how these pieces compose — and how **receptive fields** grow across blocks — is essential for architecture design.

---

## The Conv-BN-ReLU Block

A standard block applies:

$$
\mathbf{h} = \text{Pool}\!\left(\text{ReLU}\!\left(\text{BN}(W * \mathbf{x} + b)\right)\right)
$$
> **Readable form:** Input → convolution → batch normalization → ReLU → (optional) pooling.

**Batch normalization** ([BN](../../GLOSSARY.md#batch-normalization)) normalizes activations across the minibatch, stabilizing gradients and often accelerating convergence. For CNNs, BN is applied per-channel over spatial dimensions $(H, W)$.

| Component | Purpose |
|-----------|---------|
| Conv | Learn spatial features |
| BN | Stabilize distribution of activations |
| ReLU | Nonlinearity; sparsify activations |
| Pool | Downsample; add invariance |

Goodfellow notes BN can sometimes reduce generalization error enough to make [dropout](../../GLOSSARY.md#dropout) unnecessary in conv nets.

---

## Receptive Field Arithmetic

The **receptive field** of a unit is the region of the input that influences its value. For stacked layers:

r_l = r_{l-1} + (k_l - 1) \prod_{j=1}^{l-1} s_j
$$

where $r_l$ is receptive field size at layer $l$, $k_l$ is kernel size, $s_j$ is stride at layer $j$.

$$
> **Readable form:** Receptive field grows with kernel size and accumulates stride from all previous layers.

**Jump table method** (practical shortcut):

| Layer | Kernel $k$ | Stride $s$ | RF out | Jump $j$ out |
|-------|-----------|-----------|--------|-------------|
| Input | — | 1 | 1 | 1 |
| Conv1 | 3 | 1 | 3 | 1 |
| Pool1 | 2 | 2 | 4 | 2 |
| Conv2 | 3 | 1 | 8 | 2 |

Each output neuron in Conv2 "sees" an $8 \times 8$ patch of the original image.

---

## Multi-Channel Tensor Layout

CNN tensors use shape $(N, C, H, W)$ in PyTorch — batch, **channels**, height, width. Goodfellow's Section 9.5 generalizes convolution to 3-D tensors (channels × height × width):

$$
Z_{i,j,k} = \sum_{l,m,n} V_{l,\,j+m-1,\,k+n-1} \cdot K_{i,l,m,n}
$$
> **Readable form:** Output channel $i$ at position $(j,k)$ = sum over input channels and kernel positions.

**Key point:** Multi-channel convolution is generally **not commutative** — order of operations matters unless input channels equal output channels.

---

## Zero Padding Strategies

| Mode | Padding | Effect |
|------|---------|--------|
| Valid | 0 | Output shrinks |
| Same | $p = \lfloor k/2 \rfloor$ | Output size preserved (stride 1) |
| Full | $p = k - 1$ | Output grows |

**Implicit zero padding** in some frameworks pads with zeros outside the image boundary. Edge pixels receive less kernel coverage — a subtle boundary effect Goodfellow discusses in Section 9.5.

---

## NumPy: Receptive Field Calculator

```python
import numpy as np

def receptive_field_table(layers):
    """
    layers: list of dicts with keys 'kernel' (k) and 'stride' (s).
    Returns list of (rf, jump) after each layer.
    """
    rf, jump = 1, 1
    table = [("input", 1, 1)]
    for i, layer in enumerate(layers):
        k, s = layer["kernel"], layer["stride"]
        rf = rf + (k - 1) * jump
        jump = jump * s
        table.append((f"layer_{i+1}", rf, jump))
    return table

# VGG-style early stack
layers = [
    {"kernel": 3, "stride": 1},  # conv
    {"kernel": 2, "stride": 2},  # pool
    {"kernel": 3, "stride": 1},  # conv
    {"kernel": 3, "stride": 1},  # conv
    {"kernel": 2, "stride": 2},  # pool
]
for name, rf, j in receptive_field_table(layers):
    print(f"{name:10s}  RF={rf:3d}  jump={j}")

# Conv-BN-ReLU forward (simplified BN)
def conv_bn_relu(x, W, b, gamma, beta, eps=1e-5):
    # x: (C_in, H, W), W: (C_out, C_in, k, k) — simplified 1-output-channel demo
    C_out, C_in, k, _ = W.shape
    H, W_x = x.shape[1], x.shape[2]
    out_h = H - k + 1
    out_w = W_x - k + 1
    conv_out = np.zeros((C_out, out_h, out_w))
    for co in range(C_out):
        for i in range(out_h):
            for j in range(out_w):
                patch = x[:, i:i+k, j:j+k]
                conv_out[co, i, j] = np.sum(patch * W[co]) + b[co]
    # Batch norm (single-sample demo: normalize across spatial dims)
    mean = conv_out.mean(axis=(1, 2), keepdims=True)
    var = conv_out.var(axis=(1, 2), keepdims=True)
    bn_out = gamma[:, None, None] * (conv_out - mean) / np.sqrt(var + eps) + beta[:, None, None]
    return np.maximum(0, bn_out)  # ReLU
```

---

## Stacking Depth vs Width

| Design choice | Effect on capacity | Effect on RF |
|---------------|-------------------|--------------|
| More layers (depth) | More nonlinear compositions | Grows multiplicatively with stride |
| More channels (width) | More parallel feature types | Unchanged per-layer RF |
| Larger kernels | Wider per-layer RF | Fewer params than equivalent FC |

Deep narrow stacks (VGG: 3×3 convs) vs wide shallow stacks (AlexNet: mixed kernel sizes) reflect tradeoffs in parameters, compute, and optimization difficulty.

---

## 1×1 Convolutions

A $1 \times 1$ convolution mixes **channels** at each spatial position without expanding the receptive field:

$$
Z_{i,j,k} = \sum_l V_{l,j,k} \cdot K_{i,l,1,1}
$$
> **Readable form:** 1×1 conv = per-pixel linear transform across channels — dimensionality reduction or expansion.

Used heavily in Inception and ResNet bottleneck blocks to reduce channel count before expensive 3×3 convolutions.

---

## Grouped and Depthwise Convolutions

**Grouped convolution** splits channels into $g$ groups; each group convolves independently — reduces parameters and compute (ResNeXt).

**Depthwise separable** (preview for Section 9.8): depthwise conv (one kernel per input channel) followed by 1×1 pointwise conv — MobileNet's foundation.

---

## Detector Stage Terminology

Goodfellow calls the post-convolution nonlinearity the **detector stage** — the kernel proposes linear features; the activation "detects" whether each feature is present. ReLU sets negative responses to zero, creating sparse feature maps that pooling then summarizes.

---

## Worked Example: VGG Block

A VGG "block" repeats:

```
Conv 3×3, 64 filters → ReLU → Conv 3×3, 64 filters → ReLU → MaxPool 2×2
```

For $224 \times 224$ input:
- After block 1: $112 \times 112 \times 64$
- After block 2: $56 \times 56 \times 128$
- After block 3: $28 \times 28 \times 256$

Spatial halving via pooling; channels double — classic pattern trading resolution for semantic abstraction.

---

## Common Mistakes

1. **Mismatched tensor layouts** — PyTorch uses NCHW; TensorFlow historically used NHWC. Transposing silently breaks pretrained weight loading.
2. **Forgetting BN mode switch** — `model.train()` vs `model.eval()` changes BN statistics.
3. **Receptive field too small** — model cannot "see" enough context for the task (e.g., classifying whole-image scene from 7×7 RF).
4. **Padding='same' with stride > 1** — output size still shrinks; verify with the output formula.
5. **No activation between conv layers** — stacking linear convs collapses to a single linear conv.

---

## Connection to Optimization

[Chapter 08](../chapter-08-optimization/README.md) covers optimizers that train these blocks. BN interacts with [learning rate](../../GLOSSARY.md#learning-rate) — larger rates often work with BN that would diverge without it. Monitor activation histograms during training ([Section 11.5](../chapter-11-practical-methodology/section-05-debugging-strategies.md)).

---

## Key Takeaways

1. CNN chapters stack conv → activation → (optional) pool in repeatable blocks.
2. Receptive field arithmetic determines how much input context each layer sees.
3. Multi-channel conv operates on $(C, H, W)$ tensors; layout conventions matter.
4. 1×1 convs mix channels without growing spatial RF — critical for efficient deep nets.
5. BN + ReLU + conv is the standard modern building block.

---

## Reflection Questions

1. After two stride-2 pool layers, how much has the receptive field grown relative to a single 3×3 conv?
2. Why do VGG and ResNet prefer 3×3 kernels over 7×7?
3. What does batch normalization compute for a conv feature map?
4. How does a 1×1 convolution differ from a fully connected layer?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.3, 9.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Dumoulin, V., & Visin, F. (2016). A guide to convolution arithmetic for deep learning.
- Ioffe, S., & Szegedy, C. (2015). Batch normalization. *ICML*.
- [GLOSSARY.md](../../GLOSSARY.md)

---

**Previous:** [Section 9.2 - Pooling and Downsampling](./section-02-pooling-and-downsampling.md)  
**Next:** [Section 9.4 - Parameter Sharing and Equivariance](./section-04-parameter-sharing-and-equivariance.md)
