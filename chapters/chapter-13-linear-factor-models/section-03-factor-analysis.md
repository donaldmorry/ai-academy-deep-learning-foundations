# Section 13.3: Factor Analysis

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 13.1  
> **Prerequisites:** [Section 13.2](./section-02-probabilistic-pca.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Diagonal Noise Covariance

**Factor analysis** uses factorial Gaussian prior $\mathbf{h} \sim \mathcal{N}(0, I)$ and **diagonal** observation noise $\psi = \text{diag}(\sigma_1^2, \ldots, \sigma_n^2)$:

$$
\mathbf{x} \sim \mathcal{N}(\mathbf{x}; \mathbf{b} + WW^\top, \psi)
$$
> **Readable form:** Marginal x is Gaussian with low-rank plus per-dimension noise variances.

Latents capture **shared** variance; individual $\sigma_i^2$ capture **unique** variance per observed dimension.
---

## Identifiability

Factor analysis is identifiable up to rotation: $W$ can be multiplied by orthogonal $R$ without changing marginal if $\mathbf{h}$ rotates accordingly. Practitioners fix identification via constraints (e.g., $W^\top \psi^{-1} W$ diagonal).

| Model | Noise | Use when |
|-------|-------|----------|
| PPCA | $\sigma^2 I$ | Equal sensor noise |
| Factor analysis | $\text{diag}(\sigma_i^2)$ | Heterogeneous sensors |
---

## EM Algorithm

Same EM skeleton as PPCA but M-step updates each $\sigma_i^2$ separately:

1. **E-step:** $\mathbb{E}[\mathbf{h} \mid \mathbf{x}]$, $\mathbb{E}[\mathbf{h}\mathbf{h}^\top \mid \mathbf{x}]$
2. **M-step:** update $W$ and each $\sigma_i^2$

Goodfellow presents factor analysis as the classical psychometrics / econometrics tool - latent traits explain correlated questionnaire responses.
---

## vs Probabilistic PCA

PPCA ties all $\sigma_i^2$ equal - simpler, fewer parameters. Factor analysis fits unequal noise - better when sensors have different reliability. Choose via held-out log-likelihood or domain knowledge.
---

## Connection to Deep Models

Factor analysis is a **shallow generative model**. Deep extensions stack nonlinear transformations before linear factors - path to VAEs and deep Gaussian processes. Linear FA remains a baseline for interpretable latent structure.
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
# Factor analysis: per-dimension noise in diagonal psi
import numpy as np
psi = np.diag([0.5, 1.2, 0.8, 2.0])  # heterogeneous noise
W = np.random.randn(4, 2)
x = np.random.randn(100, 2) @ W.T + np.random.multivariate_normal(np.zeros(4), psi, 100)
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

1. Confusing FA with PPCA noise structure.
2. Too many factors → unidentifiable rotations.
3. Skipping centering / scaling of x.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Heterogeneous noise | Factor analysis | PPCA tied σ² |
| Few parameters | PPCA | Full covariance without structure |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| EM / latent models | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md) |
| PPCA | [Section 13.2](./section-02-probabilistic-pca.md) |

---

## Key Takeaways

1. Factor analysis uses diagonal noise ψ.
2. Latents explain shared covariance.
3. EM learns W and per-dimension σᵢ².
4. Identifiable up to rotation.
5. Generalizes PPCA with heterogeneous noise.

---

## Reflection Questions

1. How does ψ differ from PPCA?
2. What does identifiability mean for W?
3. When prefer FA over PPCA?
4. What does E-step estimate?
5. Psychometrics example?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.13.1 (FA). [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bartholomew, D. (1987). Factor analysis.

---

**Next:** [Section 13.4 - Independent Component Analysis](./section-04-independent-component-analysis.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
