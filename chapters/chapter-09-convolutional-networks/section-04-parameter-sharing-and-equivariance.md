# Section 9.4: Parameter Sharing and Equivariance

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.2, 9.3  
> **Prerequisites:** [Section 9.3](./section-03-convolutional-network-architecture-blocks.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Three Architectural Ideas

Goodfellow identifies three properties that make CNNs effective for images:

1. **Sparse connectivity** (local receptive fields)
2. **Parameter sharing** (same kernel everywhere)
3. **Equivariant representations** (translation in input → translation in features)

Together they yield **statistical efficiency** - fewer parameters, better generalization on spatial data.

---

## Sparse Connectivity

A fully connected layer connects every input to every output:

$$
h_j = f\left(\sum_i W_{ji} x_i\right) \quad \text{- all } i
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

A conv layer connects only **local neighborhoods**:

$$
h_{i,j} = f\left(\sum_{(m,n) \in \mathcal{N}_{i,j}} K_{m,n} \cdot x_{i+m,j+n}\right)
$$
> **Readable form:** Each output depends only on a small local patch - not the entire image.

This encodes the prior that useful features are **local** (edges, corners) before global (objects).

---

## Parameter Sharing

The **same kernel** $K$ is applied at every spatial position:

$$
h_{i,j} = (K * x)_{i,j}
$$
> **Readable form:** One set of kernel weights detects the same feature everywhere in the image.

| Layer type | Params for $H \times W$ input, $C$ channels |
|------------|-----------------------------------------------|
| Fully connected | $H \cdot W \cdot C_{\text{out}}$ |
| Convolution ($k \times k$) | $k^2 \cdot C_{\text{in}} \cdot C_{\text{out}}$ |

Sharing reduces parameters by factor $\approx H W$ - dramatic for large images.

---

## Tied Weights as Inductive Bias

Parameter sharing is an **inductive bias**: the network assumes features useful at one location are useful everywhere. Valid for object recognition (a cat eye detector works in any quadrant) but not for all tasks (text position matters in OCR layout).

When the assumption fails, consider attention mechanisms or fully connected layers.

---

## Translation Equivariance

A function $f$ is **equivariant** to translation if shifting the input shifts the output:

$$
f(\text{shift}(x)) = \text{shift}(f(x))
$$
> **Readable form:** Move the input, and the feature map moves the same way - feature location tracks input location.

**Convolution is translation-equivariant** (with stride 1, sufficient padding). If a cat moves right 5 pixels, the "cat ear" activation moves right 5 pixels.

---

## Pooling Adds Invariance

**Invariance** means output unchanged under transformation:

$$
f(\text{shift}(x)) \approx f(x)
$$
> **Readable form:** Small shifts in input don't change the final representation - pooling provides approximate translation invariance.

Pipeline:

```
Input --[conv: equivariant]--> Feature map --[pool: invariant]--> Coarser map
```

Classification needs invariance (cat anywhere → "cat"); localization needs equivariance (cat here → box here).

---

## Equivariance vs Invariance Summary

| Layer | Property | Useful for |
|-------|----------|------------|
| Convolution | Equivariant | Detection, segmentation |
| Max pooling | Approx. invariant | Classification |
| Global avg pool | Strong invariant | Classification head |
| Data augmentation | Trained invariance | Robustness |

---

## Other Symmetries

Standard CNNs are equivariant to **translation** only. Extensions handle other symmetries:

| Symmetry | Approach |
|----------|----------|
| Rotation | Data augmentation, group convolutions |
| Scale | Multi-scale pyramids, dilated conv |
| Reflection | Augmentation, siamese architectures |

Goodfellow notes that building in all symmetries is hard - augmentation remains the practical default.

---

## 1×1 Convolution

Pointwise conv mixes channels **without** spatial sharing across positions - not spatially shared in the same sense but shares weights across spatial locations:

```python
nn.Conv2d(256, 128, kernel_size=1)  # channel reduction
```

Used in Inception, ResNet bottlenecks - parameter-efficient channel transformation.

---

## Unshared Convolution

Rare variant: different kernels at each position (fully convolutional but not shared). Used when spatial position changes feature semantics - very expensive, seldom used.

---

## Comparison with Fully Connected Networks

```
FC layer on 224×224×3 image → first hidden (1000 units):
  Parameters: 224 × 224 × 3 × 1000 ≈ 150 million

Conv layer 3×3, 64 filters:
  Parameters: 3 × 3 × 3 × 64 ≈ 1,700
```

Sharing and locality make CNNs feasible on high-resolution images.

---

## Mathematical View of Sharing

Convolution can be written as multiplication by a **Toeplitz-structured** matrix - the weight matrix has repeated diagonals. This structure enforces sharing and sparsity simultaneously.

---

## Practical Implications

1. **Fewer training examples needed** than equivalent FC network
2. **Variable input sizes** possible (fully conv nets)
3. **Transfer learning** works - features learned on one dataset apply spatially on another
4. **Interpretability** - filter visualizations show local pattern detectors

---

## When CNN Priors Fail

| Task | Issue |
|------|-------|
| Tabular data | No spatial structure - use MLP |
| Set inputs (point clouds) | Permutation matters - use PointNet, transformers |
| Long-range dependencies in 1-D | Limited RF - use dilated conv or attention |
| Non-grid data (graphs) | Use GNN, not standard conv |

---

## Convolution as an Infinitely Strong Prior

Goodfellow Section 9.4 reframes CNNs as fully connected networks with an **infinitely strong prior**:

- Weights outside a small receptive field are **forbidden** (zero probability)
- Weights inside the field must be **tied** across spatial positions

When this prior matches the task (local, translation-reusable features), statistical efficiency soars. When it fails — precise spatial layout, long-range dependencies in one shot — CNNs **underfit** relative to less constrained models.

> Compare CNNs only to other CNNs in vision benchmarks. A permutation-invariant MLP must *learn* topology from data; a CNN has it built in.

---

## NumPy: Parameter Count and Equivariance

```python
import numpy as np

def conv2d_valid(x, kernel):
    H, W = x.shape
    kH, kW = kernel.shape
    out = np.zeros((H - kH + 1, W - kW + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(x[i:i+kH, j:j+kW] * kernel)
    return out

def shift_image(x, di, dj):
    out = np.zeros_like(x)
    si, sj = max(0, di), max(0, dj)
    ei, ej = min(x.shape[0], x.shape[0] + di), min(x.shape[1], x.shape[1] + dj)
    out[si:ei, sj:ej] = x[si - di:ei - di, sj - dj:ej - dj]
    return out

# Equivariance demo
kernel = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=float)  # vertical edge
x = np.zeros((8, 8)); x[3, 3] = 1.0
x_shift = shift_image(x, 0, 2)

out1 = conv2d_valid(x, kernel)
out2 = conv2d_valid(x_shift, kernel)
p1 = np.unravel_index(out1.argmax(), out1.shape)
p2 = np.unravel_index(out2.argmax(), out2.shape)
print(f"Peak shifts by (Δi, Δj) = ({p2[0]-p1[0]}, {p2[1]-p1[1]})")  # expect (0, 2)

# Parameter sharing savings
H, W, C_in, C_out, k = 224, 224, 3, 64, 3
fc_params = H * W * C_in * C_out
conv_params = k * k * C_in * C_out
print(f"FC layer params: {fc_params:,}  Conv params: {conv_params:,}")
print(f"Sharing reduction: {fc_params / conv_params:.0f}×")
```

---

## PyTorch: Verifying Equivariance

```python
import torch

conv = torch.nn.Conv2d(1, 1, 3, padding=1, bias=False)
conv.weight.data.fill_(1.0 / 9)

x = torch.zeros(1, 1, 8, 8)
x[0, 0, 3, 3] = 1.0
shifted_x = torch.zeros_like(x)
shifted_x[0, 0, 3, 5] = 1.0

out1 = conv(x)
out2 = conv(shifted_x)
# out2 peak is 2 pixels right of out1 peak — equivariance
```

---

## Connection to Data Augmentation

[Dataset augmentation](../chapter-07-regularization/section-03-dataset-augmentation.md) teaches **invariances** CNNs do not hard-code (scale, rotation, color). Conv provides translation equivariance; pooling adds local translation invariance; augmentation handles the rest.

---

## Key Takeaways

1. **Parameter sharing** applies one kernel everywhere - massive parameter reduction.
2. **Sparse connectivity** limits each neuron to a local receptive field.
3. Convolution is **translation-equivariant**; pooling adds **invariance**.
4. Sharing encodes the prior that features are spatially reusable.
5. CNN inductive biases fail for non-spatial or permutation-sensitive data.

---

## Reflection Questions

1. How does parameter sharing reduce overfitting on image data?
2. Why is equivariance useful for object detection but invariance for classification?
3. Give an example where the translation-sharing prior is wrong.
4. How many parameters does a 3×3 conv layer with 3 input and 64 output channels have?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.2-9.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Cohen, T., & Welling, M. (2016). Group equivariant convolutional networks. *ICML*.
- Course 3 - [Section 9.1: Convolution Operation](./section-01-the-convolution-operation.md)

---

**Next:** [Section 9.5 - Structured Outputs](./section-05-structured-outputs.md)


