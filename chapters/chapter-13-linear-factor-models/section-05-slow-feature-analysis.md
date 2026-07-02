# Section 13.5: Slow Feature Analysis

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 13.3  
> **Prerequisites:** [Section 13.4](./section-04-independent-component-analysis.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Slowness Principle

**Slow feature analysis (SFA)** learns features that **change slowly** over time while still encoding scene structure. Individual pixels change rapidly; high-level causes (object presence, position) change slowly.

Analogy: zebra stripes flicker pixel-by-pixel as the animal moves, but "zebra present" and "zebra location" evolve smoothly.
---

## Optimization Problem

Linear SFA finds $f(\mathbf{x}; \theta) = W\mathbf{x}$ minimizing temporal slowness:

$$
\min_\theta \mathbb{E}_t \big[ (f(\mathbf{x}^{(t+1)})_i - f(\mathbf{x}^{(t)})_i)^2 \big]
$$
> **Readable form:** Choose parameters that make feature $i$ change as little as possible between consecutive time steps.

subject to zero mean, unit variance, and decorrelation constraints on features.

> **Readable form:** Penalize squared change in feature i between consecutive time steps.
---

## Constraints

- $\mathbb{E}[f(\mathbf{x}^{(t)})_i] = 0$ - unique solution
- $\mathbb{E}[f(\mathbf{x}^{(t)})_i^2] = 1$ - prevent collapse to zero
- $\mathbb{E}[f_i f_j] = 0$ for $i < j$ - ordered slow features

Closed-form solution via linear algebra on time-series data.
---

## Deep and Nonlinear SFA

Apply quadratic basis expansion then stack linear SFA chapters → **deep SFA**. Learned features resemble V1 complex cells on natural video; rat navigation neurons in simulated environments.

Goodfellow notes slowness prior may be **too strong** - predicting features may beat enforcing slowness when velocity is high.
---

## Relation to Other Factor Models

| Method | Temporal signal | Objective |
|--------|-----------------|-----------|
| PCA | None | Variance |
| ICA | None | Independence |
| SFA | Yes | Slowness |

Connects unsupervised learning to **video** and **reinforcement** environments where temporal structure carries information.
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

def linear_sfa(X_t, X_tp1):
  # X_t, X_tp1: (n_samples, d) consecutive frames
  dX = X_tp1 - X_t
  C0 = np.cov(X_t.T); C1 = np.cov(dX.T)
  # Generalized eigenproblem: minimize trace of C1 subject to C0
  eigvals, eigvecs = np.linalg.eigh(np.linalg.solve(C0, C1))
  return eigvecs[:, np.argsort(eigvals)]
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

1. Applying SFA to i.i.d. images without time.
2. Too-strong slowness ignoring fast position.
3. Not whitening before eigenproblem.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Video structure | SFA | PCA on single frames |
| Biological plausibility | Slowness prior | Pure reconstruction |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Video CNNs | [Chapter 09](../chapter-09-convolutional-networks/README.md) |
| RL temporal | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-22-reinforcement-learning/README.md) |

---

## Key Takeaways

1. SFA learns slowly varying features from time series.
2. Pixels fast, causes slow - slowness principle.
3. Linear SFA solvable via generalized eigenproblem.
4. Deep SFA stacks expansions + linear SFA.
5. May be too restrictive vs predictive features.

---

## Reflection Questions

1. Why penalize feature velocity?
2. Zebra stripe intuition?
3. What constraints prevent trivial solution?
4. Deep SFA pipeline?
5. When does slowness fail?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.13.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Wiskott, L., & Sejnowski, T. (2002). SFA.

---

**Next:** [Section 13.6 - Sparse Coding](./section-06-sparse-coding.md)



---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
