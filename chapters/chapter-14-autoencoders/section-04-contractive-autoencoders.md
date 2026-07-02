# Section 14.4: Contractive Autoencoders

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 14.7  
> **Prerequisites:** [Section 14.3](./section-03-denoising-autoencoders.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Penalize Sensitivity to Input

**Contractive autoencoder (CAE)** adds penalty on encoder Jacobian:

$$
\mathcal{L} = L(\mathbf{x}, g(f(\mathbf{x}))) + \lambda \sum_i \|\nabla_\mathbf{x} h_i\|^2
$$
> **Readable form:** Reconstruction plus sum of squared sensitivities of each code unit to input changes.
---

## Local Invariance

Small perturbations of $\mathbf{x}$ should change $\mathbf{h}$ little - features capture **stable** factors (identity, pose) not nuisance pixel noise. Related to tangent propagation and robust representation learning.
---

## Computation

Jacobian penalty expensive in high dimensions - often approximated or applied to hidden activations. Trade compute for invariance quality.
---

## vs Denoising

| DAE | CAE |
|-----|-----|
| Explicit corruption | Smoothness of map |
| Stochastic training | Penalty on derivatives |
| Off-manifold push | Local contract |

Both encourage useful geometry of representation space.
---

## Theoretical Links

Goodfellow connects CAEs to denoising, manifold learning, and probabilistic modeling - local flatness of encoder approximates log-density structure.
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
# Conceptual: Jacobian penalty via finite differences
def jacobian_penalty(f, x, eps=1e-3):
    h0 = f(x)
    pen = 0
    for i in range(x.shape[1]):
        x1 = x.clone(); x1[:, i] += eps
        pen += ((f(x1) - h0) / eps).pow(2).sum()
    return pen / x.shape[1]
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

1. λ too large → collapsed constant h.
2. Full Jacobian intractable on images.
3. Ignoring border effects in finite diff.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Local invariance | CAE Jacobian penalty | Unregularized AE |
| Compute budget | DAE | Full CAE Jacobian |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Regularization | [Chapter 07](../chapter-07-regularization/README.md) |
| Representation learning | [Chapter 15](../chapter-15-representation-learning/README.md) |

---

## Key Takeaways

1. CAE penalizes encoder Jacobian norm.
2. Encourages local invariance.
3. Complements denoising approach.
4. Expensive for high-dim input.
5. Links to manifold geometry.

---

## Reflection Questions

1. What does contractive mean?
2. CAE vs DAE?
3. Why Jacobian?
4. Compute challenges?
5. What invariances learned?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.14.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Rifai, S., et al. (2011). Contractive autoencoders.

---

**Next:** [Section 14.5 - Sparse Autoencoders](./section-05-sparse-autoencoders.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
