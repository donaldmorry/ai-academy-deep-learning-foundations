# Section 9.1: The Convolution Operation

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.1  
> **Prerequisites:** [Chapter 08 - Optimization](../chapter-08-optimization/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Motivation for Convolutional Networks

Images have **spatial structure**: nearby pixels are correlated; distant pixels less so. A fully connected layer connects every input pixel to every output neuron — for a $224 \times 224$ RGB image that is $150{,}528$ inputs per neuron, ignoring locality and translation patterns.

**Convolutional neural networks** ([CNNs](../../GLOSSARY.md#convolutional-neural-network-cnn)) apply the same small **kernel** (filter) at every spatial location, detecting local features — edges, corners, textures — everywhere in the image with shared parameters.

Goodfellow motivates convolution with a physical example: tracking a spaceship with a noisy laser sensor. A **weighted average** of recent measurements, with more weight on recent readings, is a convolution of the signal $x(t)$ with a weighting function $w(a)$.

---

## Continuous Convolution

$$
s(t) = (x * w)(t) = \int x(a)\, w(t - a)\, da
$$
> **Readable form:** Output at time $t$ = integral of input values weighted by a shifted kernel.

In the sensor example, $w$ should be a valid probability density (non-negative, integrates to 1) and zero for negative arguments (no peeking into the future).

---

## Discrete Convolution

For integer time indices:

$$
s(t) = (x * w)(t) = \sum_{a=-\infty}^{\infty} x(a)\, w(t - a)
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

In practice, arrays are finite — the infinite sum becomes a sum over valid indices.

---

## 2-D Convolution on Images

For image $I$ and kernel $K$:

$$
S(i,j) = (I * K)(i,j) = \sum_m \sum_n I(m,n)\, K(i - m,\, j - n)
$$
> **Readable form:** Each output pixel = weighted sum of the input neighborhood, with the kernel flipped relative to the input index.

**Commutativity:** $I * K = K * I$ — the kernel can be flipped onto the input or the input onto the kernel. Implementations usually choose whichever indexing is simpler (Section 9.1).

---

## Cross-Correlation in Deep Learning

Neural network libraries implement **cross-correlation** — kernel *not* flipped:

$$
S(i,j) = \sum_m \sum_n I(i + m,\, j + n)\, K(m, n)
$$
> **Readable form:** Slide the kernel over the input; multiply and sum at each position — no flip.

Goodfellow states this distinction is **cosmetic for learnable kernels**: the network learns whatever orientation is needed. PyTorch `nn.Conv2d`, TensorFlow `Conv2D`, and JAX `conv_general_dilated` all use cross-correlation but call it convolution.

---

## Convolution as Sparse Matrix Multiplication

Discrete convolution equals multiplication by a **Toeplitz matrix** (1-D) or **doubly block circulant matrix** (2-D) — mostly zeros because the kernel is small relative to the image.

Goodfellow's edge-detection example (Figure 9.6): a $2$-element kernel on a $320 \times 280$ image needs $\sim 268{,}000$ multiply-adds via convolution, but a dense matrix would need $\sim 8$ billion entries. Convolution is the efficient representation when the same local linear transform applies everywhere.

---

## Stride

**Stride** $s$ skips positions between kernel placements:

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} - k}{s} \right\rfloor + 1
$$
> **Readable form:** Output height = (input minus kernel) divided by stride, plus one.

Stride-2 convolutions halve spatial dimensions — a learnable alternative to pooling ([Section 9.2](./section-02-pooling-and-downsampling.md)).

---

## Padding

**Padding** $p$ adds border values (usually zeros):

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1
$$
> **Readable form:** The operation slides a local window over the input and computes a feature value for each output location.

| Padding | Effect (stride 1) |
|---------|-------------------|
| $p = 0$ (valid) | Output shrinks |
| $p = \lfloor k/2 \rfloor$ (same) | Output size = input size |
| $p = k - 1$ (full) | Output grows |

---

## Multi-Channel Convolution

RGB input has $C_{\text{in}} = 3$ channels. A layer with $C_{\text{out}}$ filters uses kernels of shape $(C_{\text{in}}, k_H, k_W)$:

$$
S_{c}(i,j) = \sum_{c_{\text{in}}} \sum_{m,n} I_{c_{\text{in}}}(i{+}m, j{+}n)\, K_{c, c_{\text{in}}}(m,n) + b_c
$$
> **Readable form:** Each output channel sums over all input channels — detecting features across depth/color.

**Parameter count:**

$$
\text{params} = C_{\text{out}} \cdot (C_{\text{in}} \cdot k^2 + 1)
$$
> **Readable form:** The operation slides a local window over the input and computes a feature value for each output location.

Compare to a fully connected layer on the flattened image: $H \cdot W \cdot C_{\text{in}} \cdot C_{\text{out}}$ — orders of magnitude more.

---

## NumPy: Valid Convolution from Scratch

```python
import numpy as np

def conv2d_valid(image, kernel, stride=1):
    """Cross-correlation (no kernel flip) with valid padding."""
    H, W = image.shape
    kH, kW = kernel.shape
    out_h = (H - kH) // stride + 1
    out_w = (W - kW) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = image[i*stride:i*stride+kH, j*stride:j*stride+kW]
            out[i, j] = np.sum(patch * kernel)
    return out

def conv2d_multi_channel(x, kernels, bias, stride=1):
    """x: (C_in, H, W), kernels: (C_out, C_in, k, k)."""
    C_out, C_in, k, _ = kernels.shape
    H, W = x.shape[1], x.shape[2]
    out_h = (H - k) // stride + 1
    out_w = (W - k) // stride + 1
    out = np.zeros((C_out, out_h, out_w))
    for co in range(C_out):
        for i in range(out_h):
            for j in range(out_w):
                val = bias[co]
                for ci in range(C_in):
                    patch = x[ci, i*stride:i*stride+k, j*stride:j*stride+k]
                    val += np.sum(patch * kernels[co, ci])
                out[co, i, j] = val
    return out

# Edge detection: vertical Sobel-like kernel
img = np.random.randn(8, 8)
edge_kernel = np.array([[1, 0, -1],
                        [1, 0, -1],
                        [1, 0, -1]], dtype=float)
edges = conv2d_valid(img, edge_kernel)
print(f"Input {img.shape} → Output {edges.shape}")
print(f"Params for 3→64 conv 3×3: {64 * (3*9 + 1)}")  # 1792
```

---

## Output Size Calculator

```python
def conv_output_size(size, kernel, stride=1, padding=0):
    return (size + 2 * padding - kernel) // stride + 1

# ResNet stem: 224×224, 7×7 kernel, stride 2, padding 3 → 112
assert conv_output_size(224, 7, stride=2, padding=3) == 112
```

Memorize this formula — you will use it constantly when designing architectures.

---

## Valid vs Full Convolution

**Valid convolution** (Figure 9.1): output only where the kernel lies entirely inside the input — output smaller than input.

**Full convolution** pads so every input pixel is visited by the kernel center — output larger than input. Some signal-processing contexts use these terms; deep learning frameworks expose padding modes instead.

---

## 1-D, 2-D, and 3-D Convolution

| Dimension | Typical input | Application |
|-----------|---------------|-------------|
| 1-D | $(C, L)$ sequence | Audio waveforms, text characters |
| 2-D | $(C, H, W)$ image | Vision, spectrograms |
| 3-D | $(C, D, H, W)$ volume | Video, CT/MRI scans |

Goodfellow Section 9.7: convolution also handles **variable-size inputs** — a key advantage over fixed-shape matrix multiplication.

---

## Transposed Convolution (Upsampling)

**Transposed convolution** increases spatial resolution — used in segmentation decoders and GAN generators ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)). It is not the mathematical inverse of convolution, but implements learnable upsampling.

---

## Dilated (Atrous) Convolution

**Dilation rate** $d$ expands the effective kernel without adding parameters:

$$
\text{effective kernel size} = k + (k - 1)(d - 1)
$$
> **Readable form:** The kernel computes similarity in an implicit feature space without explicitly building all transformed features.

Spacing kernel elements apart grows receptive field while preserving resolution — central to DeepLab semantic segmentation.

---

## Connection to Course 1

[Course 1, Chapter 10](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md) introduced `Conv2D` in Keras. This section provides the mathematical foundation: cross-correlation, output sizing, and parameter efficiency that underpin all practical CNN training.

---

## Worked Example: ResNet Stem

$224 \times 224$ image, $7 \times 7$ conv, stride 2, padding 3:

$$
\text{out} = \left\lfloor \frac{224 + 6 - 7}{2} \right\rfloor + 1 = 112
$$
> **Readable form:** The standard ResNet first layer halves spatial resolution from 224 to 112.

---

## Common Mistakes

1. **Flipping the kernel manually** — frameworks already use cross-correlation; double-flipping learns inverted features.
2. **Off-by-one in output size** — always verify with the formula; floor division matters.
3. **Ignoring channel dimension in param count** — a 3×3 conv from 256→512 channels has $512 \times 2304 \approx 1.18$M parameters.
4. **Confusing "convolution" terminology** — in DL papers, "conv" almost always means cross-correlation.

---

## Key Takeaways

1. Convolution applies a shared kernel locally — sparse, efficient alternative to dense layers.
2. DL frameworks implement **cross-correlation** (unflipped kernel).
3. Stride downsamples; padding controls output dimensions.
4. Output size: $\lfloor (n + 2p - k)/s \rfloor + 1$.
5. Multi-channel conv sums over input channels per output filter.

---

## Reflection Questions

1. Why is cross-correlation used instead of true convolution in PyTorch?
2. How many parameters does a $3 \times 3$ conv with 64 input and 128 output channels have?
3. What is the output spatial size of a $7 \times 7$ conv with stride 2 and padding 3 on $224 \times 224$ input?
4. When would dilated convolution be preferable to pooling for receptive field growth?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Dumoulin, V., & Visin, F. (2016). A guide to convolution arithmetic for deep learning. *arXiv*.
- Course 1 — [Chapter 10: CNNs](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md)
- [GLOSSARY.md](../../GLOSSARY.md)

---

**Next:** [Section 9.2 - Pooling and Downsampling](./section-02-pooling-and-downsampling.md)
