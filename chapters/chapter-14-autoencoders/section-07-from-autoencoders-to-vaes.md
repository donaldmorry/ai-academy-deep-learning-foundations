# Section 14.7: From Autoencoders to VAEs

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 14.4  
> **Prerequisites:** [Section 14.6](./section-06-autoencoder-applications.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Deterministic Encoder Limits

Standard AE maps $\mathbf{x} \mapsto \mathbf{h}$ deterministically - no distribution over codes, holes in $\mathbf{h}$ space may decode to garbage, cannot sample novel $\mathbf{x}$ easily.
---

## Probabilistic Encoder and Decoder

**Stochastic autoencoder:** $p_{\text{enc}}(\mathbf{h}|\mathbf{x})$, $p_{\text{dec}}(\mathbf{x}|\mathbf{h})$. [Generative model](../../GLOSSARY.md#generative-model) if joint defined.

VAE sets $p(\mathbf{h})$ = prior (often $\mathcal{N}(0,I)$), trains encoder $q_\phi(\mathbf{h}|\mathbf{x})$ to approximate posterior.
---

## ELBO Objective

$$
\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q(\mathbf{h}|\mathbf{x})}[\log p(\mathbf{x}|\mathbf{h})] - D_{\text{KL}}(q(\mathbf{h}|\mathbf{x}) \| p(\mathbf{h}))
$$
> **Readable form:** Reconstruction expected under encoder samples minus KL pushing codes toward prior.

Reparameterization trick enables [backpropagation](../../GLOSSARY.md#backpropagation) through stochastic $\mathbf{h}$.
---

## What VAEs Fix

| Issue | AE | VAE |
|-------|----|----|
| Sample generation | Hard | Sample h ~ p(h), decode |
| Code space holes | Problematic | Regularized by KL |
| Probabilistic density | No | Approximate p(x) |

Full treatment: [Course 4, Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md).
---

## Bridge from Chapter 13-14

Linear FA → PPCA → nonlinear AE → probabilistic VAE. Same latent-variable story with increasing expressiveness and tractable inference approximations.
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
# VAE sketch (see Course 4 for full implementation)
import torch
import torch.nn as nn
from torch.distributions import Normal

class VAEEncoder(nn.Chapter):
    def __init__(self, d_in, d_z):
        super().__init__()
        self.fc = nn.Linear(d_in, 2 * d_z)
    def forward(self, x):
        mu, logvar = self.fc(x).chunk(2, dim=-1)
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        z = mu + eps * std  # reparameterization
        return z, mu, logvar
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

1. KL collapses to 0 (posterior collapse).
2. Treating VAE as plain AE.
3. No reparameterization → high-variance grads.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Generation | VAE | Deterministic AE |
| Sharp reconstructions | Beta-VAE tune KL | Plain MSE only |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| VAE course | [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md) |
| Stochastic encoders | [Section 14.2](./section-02-regularized-autoencoders.md) |

---

## Key Takeaways

1. Deterministic AEs lack generative sampling.
2. Stochastic enc/dec define generative models.
3. ELBO = recon − KL.
4. VAEs regularize code space.
5. Course 4 deepens VAE training.

---

## Reflection Questions

1. What holes in h space?
2. ELBO terms meaning?
3. Reparameterization trick?
4. Posterior collapse?
5. Linear → VAE path?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.14.4, 20.10. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Course 4 VAE](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)

---

**Next:** [Section 14.8 - Implementation](./section-08-implementation.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
