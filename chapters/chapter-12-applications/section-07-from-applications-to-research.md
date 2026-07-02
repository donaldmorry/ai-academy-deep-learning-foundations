# Section 12.7: From Applications to Research

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 12.7  
> **Prerequisites:** [Section 12.6](./section-06-other-applications.md); [Chapter 11 - Practical Methodology](../chapter-11-practical-methodology/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Gaps in Supervised Discriminative Practice

Part II taught feedforward nets, CNNs, RNNs, optimization, and methodology. Chapter 12's applications reveal **systematic limitations** of pure supervised discriminative learning - motivating Part III.

| Gap | Symptom | Part III direction |
|-----|---------|-------------------|
| Label scarcity | Rare classes, annotation cost | Unsupervised, semi-supervised |
| Generative needs | Synthesis, imputation | Generative models |
| Uncertainty | Overconfident predictions | Probabilistic deep models |
| Interpretability | Black-box decisions | Latent factor models |
---

## Semi-Supervised and Self-Supervised Vision

Object detection needs bounding boxes - expensive. **Unlabeled images** are abundant. Methods that learn representations without labels (autoencoders, contrastive learning) then fine-tune with few labels address this gap. Goodfellow foreshadows [representation learning](../../GLOSSARY.md#representation-learning) in Chapters 14-15.
---

## NLP: Beyond Parallel Corpora

Neural MT needs sentence pairs; most languages lack parallel data. **Monolingual pretraining** on language modeling exploits raw text - the principle behind later BERT/GPT. The book's n-gram and embedding chapters hint at this; Part III makes the probabilistic view explicit.
---

## Speech, Recommendations, and Causal Questions

ASR still benefits from **unsupervised pretraining** on unlabeled audio. Recommenders suffer **exposure bias** - models see only recommended items. Causal and bandit-aware learning remain open. Generative user models could simulate counterfactual recommendations.
---

## Transition to Part III

Part III asks: can we build **probabilistic models** $p(\mathbf{x})$ or $p(\mathbf{x}, \mathbf{h})$ that explain data, generate samples, and learn useful representations without dense labels?

Chapter 13 begins with **linear factor models** - PCA, factor analysis, ICA - the simplest [latent variable](../../GLOSSARY.md#latent-variable) story. Chapter 14 extends to **autoencoders**; later chapters reach VAEs and GANs in [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md).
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
# Conceptual: when labels are scarce, train representation first
# Phase 1: unsupervised on unlabeled X
# Phase 2: linear probe or fine-tune on small labeled set
import torch

def linear_probe(features, labels, lr=1e-2):
    clf = torch.nn.Linear(features.shape[-1], labels.max().item() + 1)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(100):
        loss = torch.nn.functional.cross_entropy(clf(features), labels)
        opt.zero_grad(); loss.backward(); opt.step()
    return clf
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

1. Assuming more supervised data always fixes the gap.
2. Ignoring distribution shift in deployment.
3. Skipping baseline linear probe after pretrain.
4. Confusing generative quality with downstream accuracy.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Label efficiency | Unsupervised pretrain + probe | Supervised only |
| Interpretability | Linear factors | End-to-end black box |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Unsupervised learning | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-19-learning-from-examples/README.md) |
| VAEs | [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md) |

---

## Key Takeaways

1. Part II applications expose limits of supervised discriminative learning.
2. Label scarcity motivates unsupervised representation learning.
3. Generative models address synthesis and density estimation.
4. Part III builds probabilistic latent-variable foundations.
5. Linear factor models (Chapter 13) precede autoencoders (Chapter 14).

---

## Reflection Questions

1. What vision task suffers most from label cost?
2. How does monolingual text help MT?
3. What is exposure bias in recsys?
4. Why start Part III with linear models?
5. Which application would you tackle with a VAE?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.12 (synthesis). [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [Chapter 13 - Linear Factor Models](../chapter-13-linear-factor-models/README.md)

---

**Next:** [Section 12.8 - Part II Synthesis](./section-08-part-ii-synthesis.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
