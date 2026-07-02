# Section 9.6: Classic Architectures

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.6, 9.11  
> **Prerequisites:** [Section 9.5](./section-05-structured-outputs.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Why Study Classic Architectures?

Goodfellow presents canonical CNN designs (Figure 9.11) not as historical curiosities but as **design pattern libraries**. Each architecture solved a specific problem — depth, vanishing gradients, parameter efficiency — that recurs in modern vision systems. Understanding LeNet, AlexNet, VGG, and ResNet explains why today's ConvNeXt and ViT hybrids look the way they do.

---

## LeNet-5 (1998)

Yann LeCun's **LeNet-5** established the conv → pool → conv → pool → FC template for digit recognition:

```
Input 32×32 → Conv 6@5×5 → Pool → Conv 16@5×5 → Pool → FC 120 → FC 84 → Softmax 10
```

| Design choice | Rationale |
|---------------|-----------|
| Small kernels (5×5) | Local feature detection |
| Subsampling (avg pool) | Translation invariance + downsampling |
| Increasing channels | More feature types at lower resolution |
| FC classifier head | Global decision from spatial features |

LeNet proved CNNs could learn useful representations end-to-end — but hardware limits kept CNNs niche until 2012.

---

## AlexNet (2012)

**AlexNet** (Krizhevsky, Sutskever, Hinton) won ImageNet 2012 by a crushing margin, launching the deep learning revolution:

| Innovation | Impact |
|------------|--------|
| ReLU activation | Faster training than sigmoid/tanh |
| Dropout on FC layers | Regularization for large models |
| GPU training (2 GPUs) | Made large-scale feasible |
| Data augmentation | Synthetic expansion of training set |
| Local response normalization | Channel competition (later replaced by BN) |

Architecture sketch:
```
224×224×3 → Conv11×11 s4 → Conv5×5 → Pool → Conv3×3 ×3 → Pool → FC4096×2 → Softmax 1000
```

**Insight:** Deeper + wider + GPU + ReLU + dropout beat hand-engineered features. AlexNet's success validated Goodfellow's thesis that depth and data scale matter.

---

## VGG (2014)

**VGG** (Simonyan & Zisserman) asked: what if we only use 3×3 convolutions?

$$
\text{two 3×3 convs} \equiv \text{one 5×5 conv}
$$
$$
\text{three 3×3 convs} \equiv \text{one 7×7 conv}
$$
> **Readable form:** Stacked small kernels = same receptive field, fewer parameters, more nonlinearities.

VGG-16 configuration:
```
Block: [Conv3×3 → ReLU] × 2 → MaxPool2×2  (×5 blocks, channels 64→128→256→512→512)
→ FC 4096 → FC 4096 → Softmax 1000
```

| VGG principle | Modern echo |
|---------------|-------------|
| Uniform 3×3 kernels | ResNet blocks, ConvNeXt |
| Double conv before pool | Repeated pattern in detectors |
| Simplicity aids transfer | Still used as backbone for segmentation |

**Cost:** 138M parameters — heavy for inference. VGG features remain popular for perceptual loss in generative models ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)).

---

## ResNet (2015)

**ResNet** (He et al.) solved the **degradation problem**: very deep plain CNNs have *higher* training error — not just overfitting, but optimization failure.

**Skip connection** (residual block):

$$
\mathbf{h}_{l+1} = \mathcal{F}(\mathbf{h}_l) + \mathbf{h}_l
$$
> **Readable form:** Layer output = learned residual transform plus the input itself (identity shortcut).

If the optimal mapping is close to identity, the network learns $\mathcal{F} \approx 0$ rather than re-learning the identity from scratch. Gradients flow directly through the shortcut path, easing training of 50–152 layer networks.

| ResNet variant | Layers | Top-1 ImageNet |
|----------------|--------|----------------|
| ResNet-34 | 34 | 73.3% |
| ResNet-50 | 50 | 76.0% |
| ResNet-101 | 101 | 77.4% |
| ResNet-152 | 152 | 77.8% |

**Bottleneck block** (ResNet-50+): 1×1 → 3×3 → 1×1 conv reduces compute in the 3×3 middle layer.

---

## Architecture Comparison

| Model | Year | Key idea | Params (approx) |
|-------|------|----------|-----------------|
| LeNet-5 | 1998 | Conv-pool template | 60K |
| AlexNet | 2012 | Deep + ReLU + GPU | 60M |
| VGG-16 | 2014 | Only 3×3 convs | 138M |
| ResNet-50 | 2015 | Skip connections | 25M |

ResNet achieves better accuracy with fewer parameters than VGG — depth with proper shortcuts beats brute-force width.

---

## NumPy: Residual Block Forward

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def residual_block(x, W1, b1, W2, b2):
    """
    Simplified 2-layer residual block (no BN).
    x: (C, H, W), W1/W2: conv weights (simplified as per-channel linear for demo).
    """
    # Main path (simplified: element-wise linear for illustration)
    main = relu(x * W1 + b1)
    main = main * W2 + b2
    # Skip connection requires matching shapes
    return relu(main + x)

# Demonstrate gradient highway intuition
np.random.seed(42)
x = np.random.randn(4, 8, 8)
W1 = np.ones_like(x) * 0.01  # near-zero transform
W2 = np.ones_like(x) * 0.01
b1 = np.zeros_like(x)
b2 = np.zeros_like(x)

out = residual_block(x, W1, b1, W2, b2)
print(f"Input mean: {x.mean():.4f}, Output mean: {out.mean():.4f}")
print(f"Residual close to identity: {np.allclose(out, relu(x), atol=0.1)}")

# Count VGG vs ResNet params (illustrative)
def count_vgg_block(c_in, c_out):
    # two 3x3 convs
    return 2 * (c_out * (c_in * 9 + 1) if c_in != c_out else c_out * (c_in * 9 + 1))

vgg_block = count_vgg_block(256, 512) + count_vgg_block(512, 512)
print(f"VGG block (256→512) params: {vgg_block:,}")
```

---

## Goodfellow's Figure 9.11: Three Classification Designs

Goodfellow compares three CNN classification architectures:

1. **Fixed-size, reshape + FC** — standard: conv-pool chain → flatten → dense classifier
2. **Variable-size, adaptive pool + FC** — pool to fixed grid (e.g., 3×3×64 = 576) regardless of input size
3. **Fully convolutional, no FC** — one feature map per class, global average pool → softmax

Each trades flexibility, parameters, and spatial preservation differently. Modern practice mostly uses (1) with fixed resize, but (3) dominates segmentation.

---

## Historical Context (Section 9.11)

Goodfellow traces CNN history from Fukushima's Neocognitron (1980) through LeCun's conv nets, the AI winter, and the 2012 AlexNet breakthrough. Key section: **ideas often precede hardware** — conv nets were theoretically sound decades before GPUs made them practical.

Neuroscience also motivated CNNs (Section 9.10): Hubel & Wiesel's simple/complex cells inspired local receptive fields and hierarchical feature extraction.

---

## Design Principles Extracted

1. **Increase depth** before width when compute allows
2. **Downsample via pool or stride** between blocks; **increase channels** when spatial dims shrink
3. **Use skip connections** when depth exceeds ~20 layers
4. **Prefer 3×3 kernels** stacked over single large kernels
5. **Match architecture to task** — classification vs detection vs segmentation

---

## Common Mistakes

1. **Copying ImageNet architecture blindly** — CIFAR-10 images are 32×32; AlexNet's 11×11 stem destroys information.
2. **No skip connections in deep nets** — plain 50-layer CNN often won't train.
3. **Ignoring batch norm** — modern ResNet training assumes BN in every block.
4. **Wrong input normalization** — pretrained models expect specific mean/std.
5. **Comparing VGG params to ResNet without noting FLOPs** — ResNet-50 is deeper but more efficient.

---

## Connection to Transfer Learning

Classic architectures pretrained on ImageNet are the backbone for [Section 9.9](./section-09-transfer-learning.md). ResNet-50 and VGG-16 remain common feature extractors despite newer architectures — because benchmarks, tooling, and community knowledge are mature.

---

## Key Takeaways

1. LeNet established the conv-pool-FC template; AlexNet proved deep CNNs scale.
2. VGG showed stacked 3×3 convs match larger kernels with fewer parameters.
3. ResNet skip connections solve deep optimization failure — $\mathbf{h}_{l+1} = \mathcal{F}(\mathbf{h}_l) + \mathbf{h}_l$.
4. Goodfellow's three classification designs trade spatial structure for flexibility.
5. Architecture choice must match task constraints (resolution, compute, output type).

---

## Reflection Questions

1. Why do two stacked 3×3 convolutions equal one 5×5 in receptive field but not in parameters?
2. What is the "degradation problem" ResNet addresses?
3. Which Goodfellow Figure 9.11 design would you use for semantic segmentation?
4. Why did AlexNet require two GPUs in 2012?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.6, 9.11. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition. *IEEE*.
- Krizhevsky, A., et al. (2012). ImageNet classification with deep CNNs. *NeurIPS*.
- Simonyan, K., & Zisserman, K. (2014). Very deep convolutional networks. *ICLR*.
- He, K., et al. (2016). Deep residual learning for image recognition. *CVPR*.
- [GLOSSARY.md](../../GLOSSARY.md)

---

**Previous:** [Section 9.5 - Structured Outputs](./section-05-structured-outputs.md)  
**Next:** [Section 9.7 - Large-Scale CNN Training](./section-07-large-scale-cnn-training.md)

