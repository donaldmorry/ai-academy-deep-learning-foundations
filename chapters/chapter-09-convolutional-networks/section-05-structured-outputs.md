# Section 9.5: Structured Outputs

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.6  
> **Prerequisites:** [Section 9.4](./section-04-parameter-sharing-and-equivariance.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Beyond a Single Label

Standard image classifiers output one label per image via a dense layer after flattening. **Structured outputs** require predictions with **spatial structure** — a label or score at every pixel, not just one vector at the end.

Goodfellow Section 9.6 covers:

- **Semantic segmentation** — class label per pixel
- **Object detection** — bounding boxes + classes
- **Dense prediction maps** — depth, surface normals, part labels

The key architectural idea: replace the final fully connected classifier with a **fully convolutional** head that preserves spatial resolution (or recovers it).

---

## The Fully Convolutional Network (FCN)

A **fully convolutional network** has no fully connected layers — only conv, activation, and pool. The final layer outputs a tensor of shape $(C_{\text{classes}}, H', W')$ where each spatial location receives a class score.

For classification of fixed-size images, Goodfellow's Figure 9.11 (right) shows an architecture with **no FC weights**:

$$
\hat{y}_{c,i,j} = \text{softmax over } c \text{ of } Z_{c,i,j}
$$
> **Readable form:** Each spatial position gets its own class probability vector — then global average pooling collapses to image-level prediction.

**Global average pooling** over each class channel yields one score per class for whole-image classification. For segmentation, skip the global pool — keep the full $(H, W)$ map.

---

## Semantic Segmentation

Given input image $\mathbf{x} \in \mathbb{R}^{3 \times H \times W}$, predict mask $\mathbf{y} \in \{1,\ldots,C\}^{H \times W}$.

**Encoder-decoder** architecture:

1. **Encoder** — standard CNN backbone downsamples (ResNet, VGG)
2. **Decoder** — transposed convolutions or bilinear upsampling + conv restore resolution
3. **Skip connections** — fuse low-level spatial detail from encoder with high-level semantics (U-Net)

**Per-pixel loss:**

$$
\mathcal{L} = -\frac{1}{HW} \sum_{i,j} \log p(y_{i,j} \mid \mathbf{x}; \theta)
$$
> **Readable form:** Average negative log-likelihood over all pixels — multi-class cross-entropy at each location.

---

## Preserving Spatial Resolution

Aggressive pooling destroys the precise locations needed for segmentation. Strategies:

| Strategy | Mechanism | Tradeoff |
|----------|-----------|----------|
| Dilated convolution | Expand RF without downsampling | More compute per pixel |
| Skip connections | Concatenate encoder features to decoder | More memory |
| Reduced pooling | Fewer pool layers in encoder | Smaller RF at top |
| FCN + upsampling | Coarse prediction, then refine | Simpler but blurrier |

Goodfellow warns (Section 9.4): pooling's translation-invariance prior is **wrong** when precise localization matters.

---

## Heatmap Outputs for Detection

Instead of predicting boxes directly, some detectors output **heatmap** tensors where peaks indicate object centers (CenterNet, older FCN-8s approaches). Each channel corresponds to a class or object property:

$$
H_c(i,j) = P(\text{class } c \text{ centered at pixel } (i,j))
$$
> **Readable form:** The expression assigns probability to the event or value using the stated model assumptions.

Non-maximum suppression on heatmaps extracts final detections.

---

## Multi-Task Structured Outputs

A single backbone can branch into multiple structured heads:

```
        ┌→ segmentation mask (H×W×C)
Encoder ┼→ depth map (H×W×1)
        └→ surface normals (H×W×3)
```

Shared conv features learn general visual representations; task-specific 1×1 conv heads produce different structured outputs. Loss is a weighted sum across tasks.

---

## NumPy: Simple FCN-Style Forward Pass

```python
import numpy as np

def softmax_2d(logits):
    """logits: (C, H, W) → class probabilities summing to 1 over C."""
    C, H, W = logits.shape
    flat = logits.reshape(C, -1)
    exp = np.exp(flat - flat.max(axis=0, keepdims=True))
    probs = exp / exp.sum(axis=0, keepdims=True)
    return probs.reshape(C, H, W)

def global_avg_pool_classify(fmap):
    """fmap: (C, H, W) class score maps → (C,) image-level logits."""
    return fmap.mean(axis=(1, 2))

def per_pixel_cross_entropy(logits, targets):
    """logits: (C,H,W), targets: (H,W) integer labels."""
  probs = softmax_2d(logits)
  H, W = targets.shape
  loss = 0.0
  for i in range(H):
    for j in range(W):
      loss -= np.log(probs[targets[i, j], i, j] + 1e-8)
  return loss / (H * W)

# Toy: 3-class, 4×4 segmentation
np.random.seed(0)
logits = np.random.randn(3, 4, 4)
targets = np.random.randint(0, 3, size=(4, 4))
print(f"Pixel CE loss: {per_pixel_cross_entropy(logits, targets):.4f}")

# Image-level via GAP
image_logits = global_avg_pool_classify(logits)
image_probs = np.exp(image_logits) / np.exp(image_logits).sum()
print(f"Image-level probs: {image_probs.round(3)}")
```

---

## Variable-Size Images

FCN architectures naturally handle variable input sizes — conv and pool operations are defined on any spatial dimensions. Only the final loss aggregation must match output and target shapes.

For batching, images are padded to a common size or processed individually. Goodfellow Figure 9.11 (center) shows variable-size handling via adaptive pooling to a fixed grid before classification.

---

## Connection to Object Detection

[Course 1, Chapter 12](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-12-object-detection/README.md) builds on structured outputs: R-CNN family uses conv feature maps + [RoI pooling](../../GLOSSARY.md#roi-pooling) to classify region proposals. Modern single-shot detectors (YOLO, RetinaNet) predict structured tensors in one forward pass.

---

## Transposed Convolution in Decoders

Decoder upsampling often uses **transposed convolution** (Section 9.1):

```python
import torch.nn as nn

# Double spatial resolution: (N, 256, 14, 14) → (N, 128, 28, 28)
upsample = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
```

Bilinear upsampling + conv is an alternative that reduces checkerboard artifacts from transposed conv.

---

## Worked Example: FCN-8s Concept

1. Run VGG encoder → feature map $7 \times 7$ on $224 \times 224$ input (32× downsample)
2. Apply $1 \times 1$ conv to produce class scores at $7 \times 7$
3. Upsample ×2 (to $14 \times 14$), add skip from pool4 features
4. Upsample ×2 (to $28 \times 28$), add skip from pool3 features
5. Upsample ×8 to full $224 \times 224$ resolution

Skip connections recover spatial precision lost to pooling.

---

## Common Mistakes

1. **Flattening before structured prediction** — destroys spatial layout needed for segmentation.
2. **Mismatched output/target resolution** — always verify encoder stride product matches downsampling factor.
3. **Wrong loss reduction** — per-pixel CE must average over $H \times W$, not batch only.
4. **Ignoring class imbalance** — background pixels dominate segmentation; use weighted CE or focal loss.
5. **Upsampling without skip connections** — coarse predictions are blurry at object boundaries.

---

## Key Takeaways

1. Structured outputs assign predictions to spatial locations, not just one label per image.
2. Fully convolutional networks remove FC layers; final conv produces per-pixel class scores.
3. Encoder-decoder + skip connections enable semantic segmentation.
4. Pooling's invariance prior conflicts with precise localization — design around it.
5. Global average pooling converts spatial class maps to image-level predictions.

---

## Reflection Questions

1. Why does flattening a conv feature map prevent per-pixel prediction?
2. How do skip connections help segmentation decoders?
3. When is global average pooling appropriate vs per-pixel softmax?
4. What loss function would you use for a depth estimation structured output?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Long, J., Shelhamer, E., & Darrell, T. (2015). Fully convolutional networks for semantic segmentation. *CVPR*.
- Ronneberger, O., et al. (2015). U-Net. *MICCAI*.
- [GLOSSARY.md](../../GLOSSARY.md)

---

**Previous:** [Section 9.4 - Parameter Sharing and Equivariance](./section-04-parameter-sharing-and-equivariance.md)  
**Next:** [Section 9.6 - Classic Architectures](./section-06-classic-architectures.md)



