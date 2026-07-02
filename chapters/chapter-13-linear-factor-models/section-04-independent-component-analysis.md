# Section 13.4: Independent Component Analysis

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 13.2  
> **Prerequisites:** [Section 13.3](./section-03-factor-analysis.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Independence vs Uncorrelation

**ICA** seeks [latent variables](../../GLOSSARY.md#latent-variable) that are **statistically independent**, not merely uncorrelated like PCA. Observed $\mathbf{x}$ is a linear mix of independent sources: $\mathbf{x} = W\mathbf{h}$.

ICA applies to **source separation**: mixed microphones, EEG artifacts, cocktail party problem.
---

## Non-Gaussian Prior Requirement

If $p(\mathbf{h})$ is factorial Gaussian, $W$ is **not identifiable** - many $W$ give same $p(\mathbf{x})$. ICA requires **non-Gaussian** sources (Laplace, Student-t) with peaks at zero → encourages **sparse** activations.

$$
p(h_i) \propto e^{-\lambda |h_i|} \quad \text{(Laplace → sparsity)}
$$
> **Readable form:** Laplace prior on each source yields L1-like sparsity in latent activations.
---

## Learning Objectives

| Approach | Idea |
|----------|------|
| Maximum likelihood | Specify p(h), transform density to p(x) |
| FastICA | Maximize non-Gaussianity (kurtosis, negentropy) |
| Infomax | Maximize mutual information |

Many ICA variants estimate $W^{-1}$ directly without explicit generative sampling - still powerful for separation.
---

## Applications

- **Audio:** separate speakers from mixed recordings
- **Neuroscience:** isolate brain signals from scalp electrodes
- **Images:** patch-level independent components resemble edge filters

Goodfellow contrasts ICA with PCA/FA: ICA finds **independent** factors; PCA finds **orthogonal variance** directions.
---

## Nonlinear ICA Preview

Nonlinear ICA and NICE (invertible stacks) extend to nonlinear mixing - foreshadows normalizing flows in [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-06-normalizing-flow-models/README.md). Linear ICA remains the conceptual baseline.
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
from numpy.linalg import svd

def ica_whiten(X):
    Xc = X - X.mean(axis=0)
    U, S, Vt = svd(Xc, full_matrices=False)
    return Xc @ Vt.T @ np.diag(1 / S) * np.sqrt(X.shape[0] - 1)
# Full FastICA: iterate contrast function on whitened data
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

1. Using Gaussian prior in ICA.
2. Fewer observations than sources.
3. Not whitening before ICA.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Source separation | ICA non-Gaussian | PCA decorrelation only |
| Interpretable sparse h | Laplace ICA | Gaussian FA |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| ICA audio demos | [Lab 13](./README.md) |
| Flows | [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-06-normalizing-flow-models/README.md) |

---

## Key Takeaways

1. ICA finds independent non-Gaussian sources.
2. Gaussian priors make W unidentifiable.
3. Laplace priors encourage sparsity.
4. Classic app: blind source separation.
5. Contrasts with PCA decorrelation.

---

## Reflection Questions

1. Why must ICA sources be non-Gaussian?
2. Cocktail party problem setup?
3. ICA vs PCA goal?
4. Role of whitening?
5. EEG application?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.13.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Hyvärinen, A. (1999). FastICA.

---

**Next:** [Section 13.5 - Slow Feature Analysis](./section-05-slow-feature-analysis.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
