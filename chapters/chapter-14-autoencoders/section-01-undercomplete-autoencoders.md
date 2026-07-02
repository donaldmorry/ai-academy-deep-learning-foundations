# Section 14.1: Undercomplete Autoencoders

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 14.1  
> **Prerequisites:** [Chapter 13 - Linear Factor Models](../chapter-13-linear-factor-models/README.md); [Chapter 06 - Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Encoder-Decoder Architecture

An [autoencoder](../../GLOSSARY.md#variational-autoencoder-vae) (deterministic case) maps input $\mathbf{x}$ to code $\mathbf{h} = f(\mathbf{x})$ and reconstruction $\mathbf{r} = g(\mathbf{h})$. Goodfellow figure 14.1: bottleneck forces useful compression.

**Goal:** not perfect copy, but learn structure that reconstructs **training distribution** samples.
---

## Undercomplete Bottleneck

When $d_h < d_x$, the network cannot copy arbitrary inputs - must capture **salient** structure (nonlinear PCA).

$$
\mathcal{L}(\mathbf{x}) = L(\mathbf{x}, g(f(\mathbf{x})))
$$
> **Readable form:** Loss measures dissimilarity between input and its reconstruction through the bottleneck.

Common $L$: MSE for real-valued data, cross-entropy for binary/multinomial pixels.
---

## Linear Case = PCA

Linear $f$, linear $g$, MSE loss → learned subspace equals **principal subspace** of data (same as PCA). Nonlinear $f$, $g$ learn **curved manifolds** - strictly more expressive.
---

## Capacity Pitfall

If encoder/decoder too powerful even with bottleneck, autoencoder may learn **indexing** (memorize example IDs) without useful features. [Regularization](./section-02-regularized-autoencoders.md) and bottlenecks prevent trivial identity.
---

## Uses

- Nonlinear dimensionality reduction
- Pretraining layers (historical)
- Feature learning for downstream classifiers
- Denoising and anomaly detection (later sections)
---

## Worked Intuition Checklist

Before deploying any model from this section, walk through a minimal example by hand:

1. Write the key equation in your own symbols and verify dimensions.
2. Trace one forward pass on a toy input (scalar, 2×2, or short sequence).
3. Identify the preprocessing step most likely to differ between train and serve.
4. Name one failure mode Goodfellow warns about for this application domain.
5. State which Part III technique could address a limitation of pure supervised learning here.

| Debugging signal | Likely cause |
|------------------|--------------|
| Train great, deploy poor | Preprocessing or resolution skew |
| Metric flat despite capacity | Wrong loss or class imbalance |
| OOM at modest batch | Model parallel or checkpointing needed |
| Reconstruction perfect, useless h | Identity mapping or no bottleneck |

### Mini exercise

Pick one equation from this section and specialize it to batch size $B=2$ and feature dimension $d=3$. Write the shapes of every tensor in the forward pass.
---

## Historical Note (Goodfellow et al.)

The textbook documents the transition from hand-crafted pipelines to end-to-end [deep learning](../../GLOSSARY.md#deep-learning). Principles that remain valid:

1. Match model capacity to data and task complexity.
2. Exploit domain structure (convolution for images, recurrence for sequences).
3. Scale compute and data when algorithms plateau.
4. Recognize when [generative models](../../GLOSSARY.md#generative-model) or [unsupervised learning](../../GLOSSARY.md#unsupervised-learning) are needed.

Modern transformers and diffusion models extend these foundations rather than replacing them.
---

## Notation and Conventions

Follow [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md) and [GLOSSARY.md](../../GLOSSARY.md) throughout Course 3. Consistent notation lets you move between Chapters 12-14 and [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-01-generative-modeling/README.md) without relearning symbols.
---

## Self-Check Before Moving On

Without looking at the code example: state the main objective in words, list two tunable hyperparameters, explain one tradeoff row, and describe the link to the next section.

---

## Code Example

```python
import torch.nn as nn

class UndercompleteAE(nn.Chapter):
    def __init__(self, d_in=784, d_code=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, d_code))
        self.decoder = nn.Sequential(nn.Linear(d_code, 256), nn.ReLU(), nn.Linear(256, d_in))
    def forward(self, x):
        h = self.encoder(x)
        return self.decoder(h), h
```

---

## Implementation Notes for Practitioners

When translating Goodfellow's notation into PyTorch or JAX:

- Distinguish **batch** and **feature** dimensions in matmul.
- Use log-space for products of probabilities.
- Seed RNGs for reproducibility ([Chapter 11](../chapter-11-practical-methodology/README.md)).
- Serialize `preprocess_config` alongside `state_dict` for serving.

### Validation protocol

| Step | Action |
|------|--------|
| 1 | Hold out stratified validation set |
| 2 | Tune hyperparameters on val only |
| 3 | Report test metrics once at end |
| 4 | Document data version and model hash |

---

## Common Pitfalls

1. Bottleneck too wide → identity mapping.
2. No normalization on inputs.
3. Evaluating on train reconstruction only.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Nonlinear manifold | Undercomplete deep AE | PCA |
| Fast inference | Amortized AE | Per-step sparse coding |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Linear factors | [Chapter 13](../chapter-13-linear-factor-models/README.md) |
| Feedforward nets | [Chapter 06](../chapter-06-deep-feedforward-networks/README.md) |

---

## Key Takeaways

1. Autoencoders: encode → decode with reconstruction loss.
2. Undercomplete h forces compression.
3. Linear AE + MSE = PCA subspace.
4. Excess capacity enables memorization.
5. Bottleneck learns salient structure.

---

## Reflection Questions

1. Why undercomplete?
2. Linear AE vs PCA?
3. What is indexing failure?
4. Choice of loss L?
5. Downstream use of h?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.14.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Section 13.7](../chapter-13-linear-factor-models/section-07-linear-factor-models-vs-deep-models.md)

---

**Next:** [Section 14.2 - Regularized Autoencoders](./section-02-regularized-autoencoders.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
