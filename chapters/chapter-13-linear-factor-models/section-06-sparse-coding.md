# Section 13.6: Sparse Coding

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 13.4  
> **Prerequisites:** [Section 13.5](./section-05-slow-feature-analysis.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Overcomplete Linear Codes

**Sparse coding** (Olshausen & Field) uses **overcomplete** dictionary $W$ ($d_h > d_x$ possible) with **sparse** activations $\mathbf{h}$. Reconstruction:

$$
\mathbf{x} \approx W\mathbf{h} + \mathbf{b}, \quad p(\mathbf{h}_i) \propto e^{-\lambda |h_i|}
$$
> **Readable form:** Reconstruct x from many basis vectors, but only a few h_i active at once.
---

## Inference vs Learning

- **Sparse coding (inference):** given $W$, find $\mathbf{h}$ minimizing reconstruction + L1 penalty - iterative (ISTA) or learned amortized encoder
- **Sparse modeling (learning):** update $W$ given inferred $\mathbf{h}$

Unlike autoencoders, classical sparse coding **optimizes h per example** at test time - expensive but flexible.
---

## L1 and Sparsity

Laplace prior on $h_i$ yields L1 penalty $\lambda \sum_i |h_i|$ - same sparsity story as ICA and [regularization](../../GLOSSARY.md#regularization). Few active units → interpretable parts (edges, textures) in natural images.
---

## Spike-and-Slab and Neuroscience

Goodfellow describes spike-and-slab models: binary presence × continuous amplitude. Sparse coding connects to V1 receptive fields and efficient coding hypotheses in neuroscience.
---

## Parametric Autoencoders

**Learned encoders** (predict $\mathbf{h}$ in one forward pass) approximate iterative sparse coding - bridge to [Chapter 14](../chapter-14-autoencoders/README.md) sparse and denoising autoencoders. List autoencoder runs inference in $O(1)$ forward pass vs iterative optimization.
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
import numpy as np

def soft_threshold(z, lam):
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0)

def ista_step(x, W, h, lam, step):
    r = x - W @ h
    return soft_threshold(h + step * W.T @ r, lam * step)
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

1. Undercomplete dictionary when overcomplete needed.
2. No L1 → dense useless codes.
3. Skipping dictionary normalization.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Interpretable parts | Overcomplete + L1 | PCA orthogonal only |
| Fast inference | Learned encoder AE | Per-example ISTA |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Sparse AE | [Chapter 14](../chapter-14-autoencoders/section-05-sparse-autoencoders.md) |
| Neuroscience | Olshausen & Field 1996 |

---

## Key Takeaways

1. Sparse coding: overcomplete W with sparse h.
2. L1 / Laplace prior induces sparsity.
3. Inference optimizes h per input.
4. Learned features resemble V1 edges.
5. Autoencoders amortize inference.

---

## Reflection Questions

1. Sparse coding vs sparse autoencoder?
2. Why overcomplete?
3. What does ISTA do?
4. Neuroscience connection?
5. Spike-and-slab intuition?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.13.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Olshausen, B., & Field, D. (1996). Sparse coding.

---

**Next:** [Section 13.7 - Linear Factor Models vs Deep Models](./section-07-linear-factor-models-vs-deep-models.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
