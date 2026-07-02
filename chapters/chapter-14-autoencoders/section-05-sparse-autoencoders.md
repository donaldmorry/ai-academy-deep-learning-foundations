# Section 14.5: Sparse Autoencoders

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 14.2.1  
> **Prerequisites:** [Section 14.4](./section-04-contractive-autoencoders.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Sparsity on Hidden Code

**Sparse autoencoder** adds $\Omega(\mathbf{h})$ to reconstruction loss:

$$
\mathcal{L} = L(\mathbf{x}, g(f(\mathbf{x}))) + \Omega(\mathbf{h})
$$
> **Readable form:** This loss is the scalar training signal: it is larger when predictions violate the target and smaller when they match.

Common: L1 penalty $\lambda \sum_i |h_i|$ or KL sparsity target against small average activation $\rho$.
---

## KL Sparsity Penalty

For sigmoid activations $\hat{\rho}_i = \mathbb{E}[h_i]$, penalize $D_{\text{KL}}(\rho \| \hat{\rho}_i)$ - encourages most units **inactive** on average, like sparse coding ([Section 13.6](../chapter-13-linear-factor-models/section-06-sparse-coding.md)).
---

## ReLU and True Zeros

ReLU + L1 can yield **exact zeros** in $\mathbf{h}$ - interpretable sparse features. Goodfellow ties to Laplace prior on $h_i$ in generative view: $-\log p(\mathbf{h}) \propto \sum |h_i|$.
---

## Overcomplete Feature Learning

Sparse overcomplete AEs learn parts-based decompositions (edges, strokes) useful for classification pretraining - historical role before ImageNet supervised pretraining dominated.
---

## Not Bayesian Weight Decay

Regularization on $\mathbf{h}$ depends on **data** - unlike weight decay as MAP prior on $\theta$. Interpret as approximate maximum likelihood in latent variable model with sparse prior.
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

class SparseAE(nn.Chapter):
    def __init__(self, d_in, d_h):
        super().__init__()
        self.enc = nn.Linear(d_in, d_h)
        self.dec = nn.Linear(d_h, d_in)
    def forward(self, x):
        h = torch.relu(self.enc(x))
        return self.dec(h), h

def kl_sparsity(rho, h, beta=3.0):
    rho_hat = h.mean(dim=0)
    return (rho * torch.log(rho / rho_hat) + (1-rho) * torch.log((1-rho)/(1-rho_hat))).sum()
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

1. ρ mismatch with ReLU stats.
2. No sparsity on overcomplete → identity.
3. Confusing h sparsity with weight sparsity.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Interpretable parts | KL / L1 on h | Dense bottleneck |
| Classification transfer | Sparse overcomplete | Tiny undercomplete |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Sparse coding | [Section 13.6](../chapter-13-linear-factor-models/section-06-sparse-coding.md) |
| L1 regularization | [Chapter 07](../chapter-07-regularization/section-02-l2-and-l1-weight-decay.md) |

---

## Key Takeaways

1. Sparse AE adds Ω(h) to loss.
2. KL penalty targets low average activation.
3. Laplace prior ↔ L1 on h.
4. Overcomplete + sparsity → parts.
5. Differs from weight decay MAP.

---

## Reflection Questions

1. KL vs L1 sparsity?
2. Choice of ρ?
3. Link to sparse coding?
4. ReLU zeros?
5. Generative interpretation?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.14.2.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)

---

**Next:** [Section 14.6 - Autoencoder Applications](./section-06-autoencoder-applications.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
