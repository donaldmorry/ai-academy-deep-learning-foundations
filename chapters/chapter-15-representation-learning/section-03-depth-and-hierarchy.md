# Section 15.3: Depth and Hierarchy

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15.3  
> **Prerequisites:** [Section 15.2](./section-02-distributed-representations.md); [Chapter 06 - Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Why Stack Layers Instead of Widening?

**Depth** - composing many nonlinear transformations - lets networks build **hierarchical representations**: edges → textures → parts → objects → scenes. Goodfellow argues depth provides **exponential representational efficiency** for some function classes: a deep network can represent the same function as a shallow network with exponentially fewer units.

Analogy: describing a novel by listing every letter (shallow, wide alphabet soup) vs chapters → paragraphs → sentences → words (deep hierarchy). The hierarchical description reuses structure and scales to long texts.

This section formalizes depth vs width and connects to CNN feature pyramids ([Chapter 09](../chapter-09-convolutional-networks/README.md)).

---

## Depth vs Width

A network with $L$ layers of width $w$ vs one hidden layer of width $W$:

| Design | Parameters (order) | Representation |
|--------|---------------------|----------------|
| Deep: $L$ layers, width $w$ | $O(L w^2)$ | Hierarchical $h_1, \ldots, h_L$ |
| Shallow: 1 hidden, width $W$ | $O(W \cdot n)$ | Single nonlinear layer |

For certain **compositional** functions (e.g., parity of $n$ bits, some circuit classes), depth-$O(\log n)$ beats width-$O(2^n)$ shallow networks - theoretical motivation for depth.

Practical function:

$$
h_\ell = \sigma(W_\ell h_{\ell-1} + b_\ell), \quad h_0 = x, \quad \hat{y} = h_L
$$
> **Readable form:** Each layer transforms the previous representation; final layer is task output or features for downstream head.

---

## Exponential Efficiency Intuition

Consider $m$ binary features combined with AND/OR trees. A **tree of depth** $O(\log m)$ computes global functions; a **single layer** may need $O(2^m)$ hidden units to represent arbitrary boolean functions of $m$ inputs (cover all entries in truth table).

Distributed representations ([Section 15.2](./section-02-distributed-representations.md)) + depth = **reuse**: subfunction computed once at layer $\ell$ feeds many branches at $\ell+1$.

$$
f(x) = f_L \circ \cdots \circ f_1(x)
$$
> **Readable form:** Composition reuses intermediate results - same edge detectors serve all object classes in early CNN layers.

---

## Hierarchical Feature Learning in CNNs

Typical vision hierarchy (Zeiler & Fergus visualization; modern ViTs differ but retain layer depth):

| Layer depth | Typical features |
|-------------|------------------|
| Early conv | Edges, color blobs |
| Mid conv | Textures, corners |
| Late conv | Object parts, motifs |
| FC / head | Class logits |

Skip connections (ResNet) and pyramids (FPN) preserve multi-scale hierarchy - shallow layers keep spatial detail, deep layers semantics.

```python
import torch.nn as nn

class ShallowWide(nn.Chapter):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(),
                                 nn.Linear(n_hidden, n_out))

class DeepNarrow(nn.Chapter):
    def __init__(self, n_in, widths, n_out):
        super().__init__()
        layers = []
        dims = [n_in] + list(widths)
        for i in range(len(dims)-1):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
        layers += [nn.Linear(dims[-1], n_out)]
        self.net = nn.Sequential(*layers)
```

For fixed parameter budget, deep narrow often generalizes better on structured data than shallow wide.

---

## Worked Example: Parameter Budget Comparison

Fix roughly $10^6$ parameters for MNIST-scale input ($n=784$, 10 classes):

| Architecture | Layout | Approx params |
|--------------|--------|---------------|
| Shallow | $784 \to 1200 \to 10$ | $\approx 9.4 \times 10^5$ |
| Deep | $784 \to 256 \to 256 \to 256 \to 10$ | $\approx 3.3 \times 10^5$ |

The deep model uses **fewer** parameters yet builds three hierarchical representations before classification. Empirically, the deep narrow net often reaches lower test error because each layer reuses subfeatures across classes.

$$
\text{params}_{\text{shallow}} \approx n \cdot W + W \cdot C, \quad \text{params}_{\text{deep}} \approx \sum_{\ell} d_{\ell-1} \cdot d_\ell
$$
> **Readable form:** Shallow width W dominates; deep sums layer products - compositional reuse lowers total weights needed for same representational rank on structured data.

---

## Width as Universal Approximation vs Depth for Structure

The **universal approximation theorem** guarantees a **single hidden layer** can approximate continuous functions arbitrarily well - but may require **exponentially many** hidden units on structured inputs. Depth trades width for composition:

| Theorem / result | Implication |
|------------------|-------------|
| Universal approximation (1 hidden layer) | Exists, but width may explode |
| Depth efficiency (circuit complexity) | Some functions need deep poly-size nets |
| Empirical CNN/Transformer scaling | Depth + width jointly scale with data |

Goodfellow cautions: theory motivates depth; **empirical validation** on your task still required ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Tradeoff Summary

| Goal | Prefer | Avoid |
|------|--------|-------|
| Image / speech / text | Deep hierarchy | Single massive FC layer |
| Small tabular ($<$20 features) | Shallow or trees | Very deep MLP |
| Limited labels | Moderate depth + pretrain | Very deep random init |
| Real-time edge inference | Shallow or distilled | 100-layer MLP |

Monitor **intermediate linear probes** when tuning depth - underfitting at all layers signals insufficient width or data, not merely "needs more epochs" ([Section 15.8](./section-08-evaluating-representations.md)).

---

## Depth and Optimization

Depth helps **representation** but complicates **optimization** (vanishing gradients, [Chapter 08](../chapter-08-optimization/README.md)). Residual connections:

$$
h_{\ell+1} = h_\ell + F_\ell(h_\ell)
$$
> **Readable form:** Layer learns residual correction F on top of identity - gradients flow directly through skip paths.

Without skip connections and good init, very deep nets may underperform shallower ones despite greater capacity - **optimization depth gap**.

---

## When Depth Helps Less

| Scenario | Depth benefit |
|----------|---------------|
| Images, speech, language | Strong |
| Small tabular with flat features | Modest; trees often competitive |
| Tiny datasets | Risk overfit; shallow + reg may win |
| Already low-dim PCA features | Diminishing returns |

Match depth to data complexity and label count ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Connection to Course 4

Deep hierarchical representations power generative models:

- **Progressive GANs** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - grow depth progressively for coarse-to-fine generation
- **U-Net diffusion** ([Chapter 08 - Diffusion](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - encoder-decoder hierarchy across noise levels
- **Multimodal transformers** ([Chapter 13](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - deep fusion of vision and language tokens

VAE hierarchical variants stack latents across depths ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)).

---

## Common Pitfalls

1. **Depth without data** - 100-layer MLP on 500 tabular rows overfits.
2. **Ignoring width** - extremely narrow deep nets underfit; balance L and w.
3. **Assuming depth = interpretability** - hierarchy is not always human-aligned.
4. **Copying ImageNet depth for tiny images** - compute waste on 32×32.
5. **Skipping residual/normalization** - deep nets fail to train.

---

## Depth Checklist Before Training

1. Count parameters vs shallow baseline at similar budget.
2. Verify gradients reach layer 1 (norm logging).
3. Run linear probes at layers 1, L/2, L.
4. Compare val accuracy vs depth sweep {2, 4, 8, 16} layers.
5. If depth hurts, check data size and residual paths first.

---

## Key Takeaways

1. Depth composes hierarchical features with exponential efficiency for structured functions.
2. CNN layers exemplify edge → part → object hierarchy.
3. Residual connections address optimization barriers of depth.
4. Depth vs width is a parameter-budget tradeoff; depth wins on perceptual data.
5. Generative models exploit hierarchical depth for coarse-to-fine synthesis.

---

## Reflection Questions

1. Construct a parity function requiring exponential shallow width.
2. Why do early CNN layers transfer across datasets better than late layers?
3. How do skip connections change gradient paths?
4. When would a deep autoencoder beat a shallow one with same parameter count?
5. How does progressive GAN training use hierarchical depth?
6. What probe metric would you use to pick optimal depth L?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Delalleau, O., & Bengio, Y. (2011). Shallow vs deep sum-product networks.
- He, K., et al. (2016). Deep residual learning for image recognition.
- Course 4 - [Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)

---

**Previous:** [Section 15.2 - Distributed Representations](./section-02-distributed-representations.md)  
**Next:** [Section 15.4 - Unsupervised Pretraining](./section-04-unsupervised-pretraining.md)
