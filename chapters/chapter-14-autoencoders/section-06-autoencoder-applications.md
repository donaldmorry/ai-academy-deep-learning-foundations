# Section 14.6: Autoencoder Applications

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 14  
> **Prerequisites:** [Section 14.5](./section-05-sparse-autoencoders.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Dimensionality Reduction

Nonlinear AE compression for visualization (t-SNE on $\mathbf{h}$), compression pipelines, and semantic hashing. Undercomplete $\mathbf{h}$ as low-dimensional embedding - nonlinear generalization of PCA.
---

## Pretraining (Historical)

Before large supervised datasets, layerwise AE/RBM pretraining initialized deep classifiers. Less critical post-ImageNet but relevant for **small labeled** domains ([Section 12.7](../chapter-12-applications/section-07-from-applications-to-research.md)).
---

## Denoising and Inpainting

DAEs remove noise, fill masked regions - applications in document cleaning, medical imaging artifact reduction. Corruption at train time must match deployment defects.
---

## Anomaly Detection

Train AE on **normal** data; high reconstruction error on anomalies:

$$
\text{score}(\mathbf{x}) = \|\mathbf{x} - g(f(\mathbf{x}))\|^2
$$
> **Readable form:** Large reconstruction error flags out-of-distribution or defective inputs.

Used in fraud, manufacturing QC, medical screening - not a silver bullet but strong baseline.
---

## Information Retrieval

Similar $\mathbf{h}$ for similar inputs → nearest-neighbor search in code space. Connects to embedding-based retrieval in recsys and NLP.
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

def anomaly_scores(model, X):
    model.eval()
    with torch.no_grad():
        X_hat, _ = model(X)
        return ((X - X_hat) ** 2).mean(dim=1)

threshold = anomaly_scores(model, X_val).quantile(0.99)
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

1. Threshold from test anomalies present.
2. AE trained on mixed normal+abnormal.
3. High capacity memorizes anomalies.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Rare defects | Reconstruction error | Supervised only |
| Visualization | 2D bottleneck + t-SNE | Raw pixels |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Anomaly / fraud | [Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-03-classification-models/section-01-classification-fundamentals.md) |
| Representation | [Chapter 15](../chapter-15-representation-learning/README.md) |

---

## Key Takeaways

1. AEs reduce dimension nonlinearly.
2. Pretraining initialized deep nets historically.
3. DAEs denoise and inpaint.
4. Reconstruction error detects anomalies.
5. Code space enables retrieval.

---

## Reflection Questions

1. Anomaly detection threshold?
2. When pretraining still useful?
3. Inpainting corruption choice?
4. Limitations of recon error?
5. h for retrieval vs classifier features?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.14 applications. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)

---

**Next:** [Section 14.7 - From Autoencoders to VAEs](./section-07-from-autoencoders-to-vaes.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
