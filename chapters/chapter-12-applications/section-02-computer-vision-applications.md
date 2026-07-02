# Section 12.2: Computer Vision Applications

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 12.2  
> **Prerequisites:** [Chapter 09 - Convolutional Networks](../chapter-09-convolutional-networks/README.md); [Section 12.1](./section-01-large-scale-deep-learning.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## From Classification to Understanding Scenes

Goodfellow's survey of computer vision applications begins where Chapter 09 leaves off: convolutional networks solved image classification, but deployed systems need **localization**, **segmentation**, **pose estimation**, and **video understanding**.

Analogy: classification is naming objects from the doorway. Detection is pointing at each object. Segmentation is painting every surface with a label.

> **Readable form:** Modern vision pipelines stack CNN backbones with task-specific heads.
---

## Object Detection: Two-Stage vs One-Stage

$$
\hat{y}_i = f_{\text{cls}}\big(f_{\text{roi}}(h; \text{box}_i)\big), \quad h = \text{CNN}(x)
$$
> **Readable form:** Extract features h, pool each box, classify.

$$
\text{score} = p(\text{class} \mid \text{cell}) \cdot \text{IoU}(\hat{b}, b_{\text{gt}})
$$
> **Readable form:** Score = class probability times box overlap.
---

## Segmentation, Pose, and Deployment

$$
\hat{M}_{i,j} = \arg\max_c \; \text{softmax}_c(F(x))_{i,j}
$$
> **Readable form:** Pick highest-scoring class at each pixel.

Face verification uses [cosine similarity](../../GLOSSARY.md#cosine-similarity). **NMS** removes duplicate boxes. mAP and IoU standardize evaluation.
---

## Generative Connections

Inpainting links to [generative modeling](../../GLOSSARY.md#generative-model). [Course 4, Chapter 08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md) and [Chapter 13](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md) supply synthetic data and CLIP embeddings.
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
class TinyDetector(nn.Chapter):
    def __init__(self, in_ch, nc):
        super().__init__()
        self.head = nn.Conv2d(in_ch, nc + 4, 1)
    def forward(self, f): return self.head(f)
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

1. Resolution mismatch at deploy.
2. Class imbalance.
3. NMS tuning.
4. Benchmark overfitting.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Mobile real-time | One-stage | Two-stage ResNet |
| Medical seg | U-Net | Heavy downsample |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| PCA | [Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md) |
| CNNs | [Chapter 09](../chapter-09-convolutional-networks/README.md) |

---

## Key Takeaways

1. Vision extends CNNs with detection and segmentation.
2. Two-stage trades speed for accuracy.
3. FCNs give dense predictions.
4. NMS and serving matter.
5. Generative models help with data.

---

## Reflection Questions

1. Why two-stage for small objects?
2. Role of FPN?
3. Face embedding privacy?
4. Semantic vs instance seg?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.12.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Ren et al. (2015). Faster R-CNN.

---

**Next:** [Section 12.3 - Speech Recognition](./section-03-speech-recognition.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
