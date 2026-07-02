# Section 14.3: Denoising Autoencoders

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 14.5  
> **Prerequisites:** [Section 14.2](./section-02-regularized-autoencoders.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Corrupt Input, Reconstruct Clean

**Denoising autoencoder (DAE)** minimizes $L(\mathbf{x}, g(f(\tilde{\mathbf{x}})))$ where $\tilde{\mathbf{x}}$ is corrupted version of $\mathbf{x}$ (masking noise, Gaussian noise, salt-and-pepper).

> **Readable form:** Train to recover original x from noisy or masked input x̃.
---

## Manifold Learning Intuition

Data concentrate on low-dimensional manifold. Corruption pushes $\tilde{\mathbf{x}}$ off manifold; denoising forces $f$ to map back to manifold structure - learns **score** / tangent directions (Alain & Bengio theory).
---

## Corruption Processes

| Noise | Effect |
|-------|--------|
| Gaussian | Local smoothing |
| Masking | Inpainting-like |
| Salt-and-pepper | Robust features |

$C(\tilde{\mathbf{x}} \mid \mathbf{x})$ defines training pairs - must cover modes seen at test time.
---

## Overcomplete DAEs

DAEs work with **overcomplete** architectures - corruption prevents identity. Connects to [Chapter 07](../chapter-07-regularization/section-04-noise-robustness.md) noise robustness and generative modeling.
---

## Score Matching Connection

Under Gaussian noise, DAE training approximates **score matching** - learning $\nabla_\mathbf{x} \log p(\mathbf{x})$ - linking to energy-based models and diffusion (modern view beyond book).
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
import torch

def corrupt(x, noise=0.3):
    return x + noise * torch.randn_like(x)

def dae_step(model, x, opt):
    x_tilde = corrupt(x)
    x_hat, _ = model(x_tilde)
    loss = ((x - x_hat) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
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

1. Corruption too weak → identity.
2. Train/test corruption mismatch.
3. Measuring denoise on wrong noise level.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Manifold learning | DAE | Plain AE |
| Missing data | Masking DAE | Drop features only |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Noise robustness | [Chapter 07](../chapter-07-regularization/section-04-noise-robustness.md) |
| Diffusion | [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md) |

---

## Key Takeaways

1. DAE reconstructs clean x from corrupted x̃.
2. Learns data manifold structure.
3. Allows overcomplete capacity.
4. Links to score matching.
5. Corruption design matters.

---

## Reflection Questions

1. Why corrupt inputs?
2. Manifold intuition?
3. Gaussian noise role?
4. DAE vs dropout?
5. Score matching link?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.14.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Vincent, P., et al. (2008). Denoising autoencoders.

---

**Next:** [Section 14.4 - Contractive Autoencoders](./section-04-contractive-autoencoders.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
