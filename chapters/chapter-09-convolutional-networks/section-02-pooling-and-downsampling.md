# Section 9.2: Pooling and Downsampling

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.3  
> **Prerequisites:** [Section 9.1](./section-01-the-convolution-operation.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Three Stages of a Conv Layer

Goodfellow describes a typical convolutional layer as three stages (Figure 9.7):

1. **Convolution stage** — parallel affine transforms (kernels) produce linear activations
2. **Detector stage** — nonlinear activation (e.g., [ReLU](../../GLOSSARY.md#relu)) applied element-wise
3. **Pooling stage** — a **pooling function** summarizes nearby detector outputs

> **Pooling** replaces the value at one spatial location with a summary statistic of a local neighborhood. It is the primary mechanism CNNs use to gain **translation invariance** and reduce spatial resolution.

---

## What Pooling Does Mathematically

For a detector output map $D$ of shape $H \times W$, max pooling with pool size $k$ and stride $s$ produces:

$$
P(i,j) = \max_{0 \leq u,v < k} D(i \cdot s + u,\; j \cdot s + v)
$$
> **Readable form:** Each pooled output = maximum value inside a $k \times k$ window, stepping $s$ pixels at a time.

**Average pooling** replaces $\max$ with mean; **L2 pooling** uses the Euclidean norm. Max pooling is the default in most vision architectures because it preserves the strongest activation (edge, texture peak) while discarding exact position.

---

## Translation Invariance

**Invariance** means: if the input shifts slightly, the output stays (approximately) the same.

Goodfellow's Figure 9.8 demonstrates max pooling: when the input shifts one pixel right, only half the pooled outputs change — because pooling cares about the *maximum* in a neighborhood, not its exact pixel coordinates.

| Property | Convolution | Pooling |
|----------|-------------|---------|
| Translation | **Equivariant** — shift in → shift out | **Invariant** — small shift → same output |
| Role | Detect features everywhere | Summarize "is feature present?" |
| Parameters | Learnable kernels | Usually none |

This matters when the task cares about *presence* more than *location* — e.g., "does this image contain a face?" not "is the left eye at pixel (142, 87)?"

---

## Pooling as an Infinitely Strong Prior

From Section 9.4, pooling encodes the prior that the learned function should be **invariant to small translations**. When that assumption is correct, statistical efficiency improves dramatically. When it is wrong — e.g., precise corner localization, keypoint detection — aggressive pooling **increases training error** and destroys spatial detail.

Architectures like Inception (Szegedy et al.) pool on some channels but not others, mixing invariant and spatially precise features.

---

## Downsampling via Stride

Pooling is not the only way to shrink spatial dimensions:

| Method | Mechanism | Learnable? |
|--------|-----------|------------|
| Max/average pool | Summary statistic | No |
| Strided convolution | Skip kernel positions | Yes |
| Global average pool | Entire map → one value | No |

**Strided convolution** (stride $s > 1$) downsamples while learning the reduction. Modern ResNet-style networks often use stride-2 convolutions instead of pool layers in the stem.

**Global average pooling (GAP)** averages each channel's entire spatial map to a single scalar. Used in fully convolutional classifiers (Section 9.6) — no flatten + dense layer needed.

---

## Output Size with Pooling

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} - k}{s} \right\rfloor + 1
$$
> **Readable form:** Same formula as convolution — pool width $k$, stride $s$.

For $H_{\text{in}} = 32$, $k = 2$, $s = 2$: output is $16 \times 16$ — halving each spatial dimension.

---

## NumPy: Max Pool and Global Average Pool

```python
import numpy as np

def max_pool2d(x, pool_size=2, stride=2):
    """x: (H, W) array. Returns pooled output."""
    H, W = x.shape
    out_h = (H - pool_size) // stride + 1
    out_w = (W - pool_size) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = x[i*stride:i*stride+pool_size,
                      j*stride:j*stride+pool_size]
            out[i, j] = patch.max()
    return out

def global_avg_pool2d(x):
    """x: (C, H, W). Returns (C,) vector."""
    return x.mean(axis=(1, 2))

# Demonstrate translation invariance
detector = np.array([[0.1, 1.0, 0.2, 0.1],
                     [0.3, 0.1, 1.0, 0.2],
                     [0.0, 0.3, 0.1, 1.0]], dtype=float)
shifted = np.roll(detector, 1, axis=1)  # shift right 1 pixel

p_orig = max_pool2d(detector, pool_size=3, stride=1)
p_shift = max_pool2d(shifted, pool_size=3, stride=1)
print("Original pooled:", p_orig.flatten())
print("Shifted pooled: ", p_shift.flatten())
print("Values unchanged:", np.sum(p_orig == p_shift), "of", p_orig.size)
```

Run this to see Goodfellow's Figure 9.8 intuition: many pooled values survive a one-pixel shift.

---

## Variable-Size Inputs

Pooling enables classification of **variable-size images**. By adjusting pool region offsets, the network can produce a fixed number of summary statistics regardless of input dimensions — e.g., four quadrant summaries for any image size (Section 9.3).

This is why early CNNs could classify images of different resolutions without resizing to a single fixed size (though modern practice standardizes input size for batching efficiency).

---

## Fewer Pooling Units Than Detectors

Pooling regions spaced $k$ pixels apart (stride $k$) produce roughly $k^2$ fewer outputs. Benefits:

- Next layer processes fewer inputs → faster compute
- If the next layer is fully connected, parameter count drops proportionally
- Improved statistical efficiency (fewer parameters to estimate)

Figure 9.10 in Goodfellow shows max pooling with pool width 3 and stride 2 — output size reduced by factor ~2.

---

## Max Pooling vs Average Pooling

| Pool type | Best for | Weakness |
|-----------|----------|----------|
| Max | Sparse strong features (edges, parts) | Loses spatial averaging info |
| Average | Dense smooth fields (blurred textures) | Weak features diluted by background |
| Global avg | Final classification head | Destroys all spatial structure |

**Maxout networks** (Goodfellow et al., 2013) extend the idea: multiple filters + max across channels learns which transformation to be invariant to (Figure 9.9) — a digit "5" detector at different rotations, max-pooled into one invariant response.

---

## Worked Example: Receptive Field Growth

Stack: Conv 3×3 → ReLU → MaxPool 2×2 (stride 2) → Conv 3×3.

After pool, each output pixel "sees" a $6 \times 6$ region of the original input (2× the conv receptive field due to pooling). Deeper layers indirectly connect to larger input regions (Figure 9.4) — this is how CNNs build hierarchical representations.

---

## Common Mistakes

1. **Pooling before learning useful features** — early aggressive pooling loses fine detail needed for small objects.
2. **Confusing equivariance and invariance** — conv layers are equivariant; pooling adds invariance. You need both, at different stages.
3. **Using max pool on regression targets** — pooling is for feature maps, not label maps (use appropriate downsampling for segmentation labels).
4. **Ignoring padding in pool size formula** — most frameworks use valid pooling (no padding) unless specified.
5. **Global pool too early** — collapses spatial information before the network has extracted discriminative features.

---

## Connection to Regularization

Pooling limits model capacity by discarding spatial precision — a structural regularizer complementary to [dropout](../../GLOSSARY.md#dropout) and [dataset augmentation](../chapter-07-regularization/section-03-dataset-augmentation.md). Together they help CNNs generalize from limited labeled data.

---

## PyTorch Equivalents

```python
import torch.nn as nn

# Max pool: kernel 2, stride 2 → halves spatial dims
pool = nn.MaxPool2d(kernel_size=2, stride=2)

# Global average pool: (N, C, H, W) → (N, C, 1, 1)
gap = nn.AdaptiveAvgPool2d(1)
```

---

## Key Takeaways

1. Pooling summarizes local neighborhoods — primarily via max or average.
2. Max pooling yields approximate **translation invariance** for small shifts.
3. Pooling downsamples, reducing compute and parameters in subsequent layers.
4. Strided conv and GAP are modern alternatives with different tradeoffs.
5. Pooling encodes a strong prior — wrong for tasks needing precise localization.

---

## Reflection Questions

1. Why does max pooling produce invariance while convolution produces equivariance?
2. When would average pooling outperform max pooling?
3. How does global average pooling enable fully convolutional classification without dense layers?
4. Why might a segmentation network avoid pooling in its encoder, or use dilated convolutions instead?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.3–9.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Zhou, Y. T., & Chellappa, R. (1988). Computation of optical flow using a neural network. *IEEE ICNN*.
- Boureau, Y.-L., et al. (2010). A theoretical analysis of feature pooling in visual recognition. *ICML*.
- [GLOSSARY.md](../../GLOSSARY.md) — ReLU, dropout

---

**Previous:** [Section 9.1 - The Convolution Operation](./section-01-the-convolution-operation.md)  
**Next:** [Section 9.3 - Convolutional Network Architecture Blocks](./section-03-convolutional-network-architecture-blocks.md)
