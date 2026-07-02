# Section 13.1: Motivation for Factor Models

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 13.1  
> **Prerequisites:** [Chapter 12 - Applications](../chapter-12-applications/README.md); [Chapter 03 - Probability](../chapter-03-probability-information-theory/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Part III: Probabilistic Modeling

Goodfellow opens Part III by asking: can we build $p_{\text{model}}(\mathbf{x})$ that predicts any variable given others? Many models use [latent variables](../../GLOSSARY.md#latent-variable) $\mathbf{h}$ with $p_{\text{model}}(\mathbf{x}) = \mathbb{E}_h[p_{\text{model}}(\mathbf{x} \mid \mathbf{h})]$.

**Linear factor models** are the simplest generative latent-variable family - foundations for autoencoders and deep generative models.
---

## The Generative Story

Sample factors $\mathbf{h} \sim p(\mathbf{h})$ (factorial prior), then generate observation:

$$
\mathbf{x} = W\mathbf{h} + \mathbf{b} + \text{noise}
$$
> **Readable form:** Observed vector x equals linear mix of latent factors h plus bias and noise.

Figure 13.1 in the book: independent latents $\mathbf{h}$ combine linearly to produce correlated observables $\mathbf{x}$ - explaining covariance structure.
---

## Why Linear First?

| Reason | Benefit |
|--------|---------|
| Tractable inference | Closed-form or EM solutions |
| Interpretability | Factors often map to variance modes |
| Bridge to PCA | Connects to classical stats |
| Foundation | Nonlinear models extend same story |

[Unsupervised learning](../../GLOSSARY.md#unsupervised-learning) discovers structure without labels - critical when annotation is expensive ([Section 12.7](../chapter-12-applications/section-07-from-applications-to-research.md)).
---

## Dimensionality Reduction View

When $d_h < d_x$, factors compress data while enabling reconstruction. This previews **undercomplete autoencoders** ([Chapter 14](../chapter-14-autoencoders/README.md)): same bottleneck idea with nonlinear $f$ and $g$.

PCA (Course 1) finds orthogonal directions of maximum variance; probabilistic PCA (next section) adds a generative noise model.
---

## When Linear Models Break

Linear factors assume **global linear structure**. Manifolds curved in input space need nonlinear encoders. Still, linear models remain baselines for neuroscience (ICA), finance (factor models), and understanding identifiability before deep generative training.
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

def synthesize_factor_data(n, d_h, d_x, W, b, noise_std=0.1):
    h = np.random.randn(n, d_h)  # factorial Gaussian prior
    x = h @ W.T + b + noise_std * np.random.randn(n, d_x)
    return x, h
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

1. Confusing latent factors with principal components without noise model.
2. Using too many factors without identifiability care.
3. Expecting linear models on clearly nonlinear manifolds.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Interpretability | Small d_h linear | Huge nonlinear black box |
| Data scarce | Linear + strong prior | Deep overparameterized |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| PCA | [Course 1, Chapter 06](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md) |
| Probabilistic models | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md) |

---

## Key Takeaways

1. Part III models $p(\mathbf{x})$ with latent variables.
2. Linear factor models: $\mathbf{x} = W\mathbf{h} + \mathbf{b} + \text{noise}$.
3. Factorial priors on $\mathbf{h}$ yield tractable learning.
4. Low-dimensional $\mathbf{h}$ enables compression.
5. Nonlinear manifolds motivate deep extensions.

---

## Reflection Questions

1. What is the generative story for factor models?
2. How do latents explain covariance in $\mathbf{x}$?
3. Why start linear before autoencoders?
4. When does linearity fail?
5. Link to unsupervised learning?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.13 intro. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 03 - Probability](../chapter-03-probability-information-theory/README.md)

---

**Next:** [Section 13.2 - Probabilistic PCA](./section-02-probabilistic-pca.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
