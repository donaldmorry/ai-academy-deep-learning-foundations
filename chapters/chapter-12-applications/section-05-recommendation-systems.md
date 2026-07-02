# Section 12.5: Recommendation Systems

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 12.5  
> **Prerequisites:** [Section 12.4](./section-04-natural-language-processing.md); [Chapter 05 - Machine Learning Basics](../chapter-05-machine-learning-basics/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Recommendations as Embedding Learning

Recommendation systems predict user interest in items - movies, products, ads. Goodfellow frames them as **matrix factorization** and **embedding** problems: users and items map to vectors; interaction score is an inner product or neural function of embeddings.

Analogy: each user and item gets coordinates in "taste space"; high dot product means likely click or purchase.
---

## Collaborative Filtering

**Collaborative filtering** uses behavior (ratings, clicks) without explicit item features. Low-rank factorization approximates sparse user-item matrix $R$:

$$
R \approx U V^\top, \quad \hat{r}_{ui} = \mathbf{u}_u^\top \mathbf{v}_i
$$
> **Readable form:** Predicted rating for user u and item i equals dot product of their embedding vectors.

Alternating least squares or SGD minimize squared error on observed entries plus [regularization](../../GLOSSARY.md#regularization) on factors.
---

## Deep Learning for Recommendations

Neural nets extend linear factorization: concatenate user/item embeddings with context features, pass through MLP:

$$
\hat{y} = f_{\text{MLP}}\big([\mathbf{e}_u; \mathbf{e}_i; \mathbf{c}]\big)
$$
> **Readable form:** Score is a nonlinear function of user embedding, item embedding, and context features.

**Wide & Deep**, **DeepFM**, and **two-tower** models power industrial recommender stacks at billion-user scale.
---

## Cold Start, Exploration, and Feedback Loops

| Challenge | Approach |
|-----------|----------|
| Cold start (new user/item) | Content features, demographics |
| Sparse data | Pretrain on logs, transfer |
| Exploration | Bandits, randomized buckets |
| Feedback loops | Position bias correction |

Goodfellow warns that deployed recommenders shape future data - evaluation must account for **selection bias**.
---

## Scale and Privacy

Industrial systems shard embeddings across parameter servers ([Section 12.1](./section-01-large-scale-deep-learning.md)). Privacy regulations motivate federated learning and on-device models. Generative models can augment sparse interaction logs with synthetic user profiles - connecting to [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-01-generative-modeling/README.md).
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
import torch.nn as nn

class MatrixFactorization(nn.Chapter):
    def __init__(self, n_users, n_items, k=64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, k)
        self.item_emb = nn.Embedding(n_items, k)
    def forward(self, u, i):
        return (self.user_emb(u) * self.item_emb(i)).sum(dim=-1)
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

1. Training on clicked-only logs without debiasing.
2. Leakage from future interactions.
3. Overfitting popular items.
4. Ignoring temporal drift in tastes.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Interpretability | Linear factorization | Black-box MLP |
| Cold start | Content + hybrid | Pure collaborative only |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Matrix methods | [Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/README.md) |
| Embeddings in NLP | [Section 12.4](./section-04-natural-language-processing.md) |

---

## Key Takeaways

1. Recommendations map users and items to embeddings.
2. Collaborative filtering factorizes sparse interaction matrices.
3. Deep models add nonlinear feature interactions.
4. Cold start and bias require careful evaluation.
5. Scale needs distributed embedding tables.

---

## Reflection Questions

1. How does matrix factorization relate to SVD?
2. What is position bias in click logs?
3. When prefer two-tower vs single MLP?
4. How do feedback loops hurt evaluation?
5. Why are embeddings natural for recsys?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.12.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Cheng, H.-T., et al. (2016). Wide & Deep Learning.

---

**Next:** [Section 12.6 - Other Applications](./section-06-other-applications.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
