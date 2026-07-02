# Section 13.7: Linear Factor Models vs Deep Models

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 13  
> **Prerequisites:** [Section 13.6](./section-06-sparse-coding.md); [Chapter 06 - Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## When Linear Suffices

Linear factor models excel when:

- Data lie near a **global linear subspace** (PCA/PPCA)
- Noise structure is Gaussian and understood (FA)
- **Independent sources** mix linearly (ICA)
- **Temporal slowness** dominates (SFA)
- **Sparse overcomplete** codes fit (sparse coding)

Fast, interpretable, closed-form or convex subproblems.
---

## When Nonlinearity Is Required

| Phenomenon | Linear failure | Deep approach |
|------------|----------------|---------------|
| Curved manifolds | Poor reconstruction | Nonlinear autoencoder |
| Hierarchical features | Single linear layer | Deep CNN / MLP encoder |
| Complex $p(\mathbf{x})$ | Gaussian marginal only | VAE, GAN, flows |

Goodfellow: linear models are **building blocks** in mixture models and deep probabilistic stacks - not obsolete.
---

## Autoencoder as Nonlinear Factor Model

Replace $\mathbf{x} = W\mathbf{h}$ with $\mathbf{h} = f(\mathbf{x})$, $\mathbf{r} = g(\mathbf{h})$:

$$
\mathcal{L} = \|\mathbf{x} - g(f(\mathbf{x}))\|^2
$$
> **Readable form:** Encode to h, decode to reconstruction; minimize distance from original.

Linear encoder/decoder with MSE → PCA subspace. Nonlinear → nonlinear manifold learning ([Chapter 14](../chapter-14-autoencoders/README.md)).
---

## Probabilistic Extension

Directed models $p(\mathbf{h}) p(\mathbf{x} \mid \mathbf{h})$ generalize to VAE:

$$
\mathcal{L}_{\text{VAE}} = \mathbb{E}_{q(\mathbf{h}|\mathbf{x})}[\log p(\mathbf{x}|\mathbf{h})] - D_{\text{KL}}(q(\mathbf{h}|\mathbf{x}) \| p(\mathbf{h}))
$$
> **Readable form:** Reconstruction term plus penalty pushing encoder distribution toward prior - [VAE](../../GLOSSARY.md#variational-autoencoder-vae) in Course 4.
---

## Chapter 13 Synthesis

| Model | Key assumption |
|-------|----------------|
| PPCA / FA | Gaussian linear generative |
| ICA | Independent non-Gaussian |
| SFA | Slow temporal features |
| Sparse coding | Sparse overcomplete h |

Chapter 14 **autoencoders** inherit reconstruction + bottleneck/sparsity/denoising ideas with [neural network](../../GLOSSARY.md#neural-network) encoders.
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

linear_ae = nn.Sequential(nn.Linear(784, 64), nn.Linear(64, 784))
deep_ae = nn.Sequential(
    nn.Linear(784, 256), nn.ReLU(),
    nn.Linear(256, 64), nn.ReLU(),
    nn.Linear(64, 256), nn.ReLU(),
    nn.Linear(256, 784),
)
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

1. Using linear PCA on curved Swiss roll.
2. Deep AE without bottleneck → identity.
3. Ignoring probabilistic interpretation.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Curved manifold | Deep autoencoder | PCA |
| Exact inference h | Sparse coding iterate | Amortized encoder |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Autoencoders | [Chapter 14](../chapter-14-autoencoders/README.md) |
| VAE | [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md) |

---

## Key Takeaways

1. Linear factors suffice for global linear structure.
2. Nonlinear manifolds need deep encoders.
3. Autoencoders are nonlinear factor models.
4. VAEs add probabilistic latents.
5. Chapter 13 prepares Chapter 14.

---

## Reflection Questions

1. When is PCA enough?
2. Swiss roll example?
3. How linear AE relates PCA?
4. What does VAE add?
5. Compare ICA to sparse AE?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.13 synthesis. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 14 - Autoencoders](../chapter-14-autoencoders/README.md)

---

**Next:** [Chapter 14 - Autoencoders](../chapter-14-autoencoders/README.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
