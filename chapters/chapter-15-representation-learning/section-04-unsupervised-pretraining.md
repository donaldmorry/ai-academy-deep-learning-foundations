# Section 15.4: Unsupervised Pretraining

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15.4  
> **Prerequisites:** [Section 15.3](./section-03-depth-and-hierarchy.md); [Chapter 14 - Autoencoders](../chapter-14-autoencoders/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Learning Features Before Labels

**Unsupervised pretraining** learns parameters $\theta$ on unlabeled data by maximizing an unsupervised objective (reconstruction, contrastive agreement, masked prediction), then **fine-tunes** on labeled data for the downstream task.

Historically (2006-2012), deep belief networks and stacked autoencoders made deep supervised training feasible. Today, **BERT**, **SimCLR**, and **MAE** are modern pretraining - same principle, better objectives and scale.

Analogy: learning to read music theory before performing a specific concerto. Unlabeled practice builds transferable skill; labeled fine-tuning specializes.

Goodfellow traces the arc: pretraining mattered when labels were scarce and optimization was hard; ImageNet supervised pretraining dominated mid-2010s; self-supervised pretraining returned at web scale.

---

## Historical: Greedy Layer-Wise Training

**Deep Belief Networks (DBNs)** and **stacked RBM/autoencoder** training:

1. Train layer 1 on $x$ with unsupervised loss; freeze or slow-update.
2. Train layer 2 on $h_1 = f_1(x)$; repeat.
3. Unroll into deep net; fine-tune with supervised loss on labels.

$$
\theta^* = \arg\min_\theta \mathcal{L}_{\text{sup}}(\theta; \mathcal{D}_{\text{labeled}}), \quad \theta \leftarrow \text{pretrain}(\mathcal{D}_{\text{unlabeled}})
$$
> **Readable form:** Initialize θ from unsupervised pretraining, then minimize supervised loss on labeled set - better init than random.

Greedy layer-wise training approximates joint training; end-to-end fine-tuning remains essential.

---

## Autoencoder and Denoising Pretraining

Chapter 14 covered **stacked denoising autoencoders (SDAE)**:

- Each layer learns robust features via corruption ([Section 14.3](../chapter-14-autoencoders/section-03-denoising-autoencoders.md))
- Encoder weights initialize classifier backbone

Contrast with **supervised-only** training from random init - pretraining acts as **regularization** and **optimization catalyst** when labels are few.

| Era | Pretraining method | Downstream |
|-----|-------------------|------------|
| 2006-2012 | RBM, SDAE | MLP/CNN classifiers |
| 2012-2018 | Supervised ImageNet | Transfer fine-tune |
| 2018-present | SSL: contrastive, masked | NLP, vision, multimodal |

---

## Modern Self-Supervised Pretraining

**Contrastive learning** (SimCLR, MoCo): maximize agreement between augmented views of same image:

$$
\mathcal{L} = -\log \frac{\exp(\mathrm{sim}(z_i, z_j)/\tau)}{\sum_k \exp(\mathrm{sim}(z_i, z_k)/\tau)}
$$
> **Readable form:** Pull together embeddings of two augmentations of the same image; push away others in batch - InfoNCE loss.

**Masked autoencoding** (BERT, MAE): predict masked tokens/patches from context - denoising on structured inputs.

These objectives learn $f(x)$ without labels, then attach linear probe or fine-tune full model ([Section 15.8](./section-08-evaluating-representations.md)).

```python
# Sketch: two-view contrastive pretrain head
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Chapter):
    def __init__(self, dim_in, dim_proj=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_in, dim_in), nn.ReLU(),
                                 nn.Linear(dim_in, dim_proj))

    def forward(self, h):
        z = self.net(h)
        return F.normalize(z, dim=-1)

def info_nce(z1, z2, tau=0.1):
    logits = (z1 @ z2.T) / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return F.cross_entropy(logits, labels)
```

---

## When Pretraining Still Matters

| Condition | Pretraining value |
|-----------|-------------------|
| Few labels | High - SSL + fine-tune |
| Domain shift from ImageNet | High - domain-specific SSL |
| Abundant in-domain labels | Lower - supervised from scratch competitive |
| Very small models on tabular | Often low - trees/XGBoost win |

Medical imaging, satellite, and industrial domains benefit from **in-domain unsupervised pretraining** when public pretrained weights mismatch sensors.

---

## Layer-Wise vs End-to-End: A Historical Comparison

| Stage | Layer-wise RBM/SDAE (2006-2012) | Modern SSL (2018+) |
|-------|----------------------------------|---------------------|
| Objective | Reconstruction / CD | Contrastive / masked prediction |
| Scale | Thousands of examples | Millions to billions |
| Fine-tune | Required, often fragile | Strong out-of-box transfer |
| Theoretical role | Better init for non-convex loss | Learn invariances directly |

Goodfellow notes the **underlying hypothesis** persisted: unsupervised signal shapes $f(x)$ so supervised head needs fewer labels. What changed is **objective design** and **compute**, not the representation-learning goal.

---

## Worked Example: Label Efficiency Curve

Define labeled fraction $\alpha = |\mathcal{D}_L| / |\mathcal{D}|$. Plot accuracy vs $\alpha$:

$$
\mathrm{Acc}(\alpha) \approx \mathrm{Acc}_{\max} \left(1 - e^{-\kappa \alpha}\right)
$$
> **Readable form:** Saturating curve - pretraining raises $\kappa$ (reach high accuracy with fewer labels) and often raises $\mathrm{Acc}_{\max}$.

Protocol for papers and Lab 15:

1. Pretrain on $\mathcal{D}_U$ with chosen SSL/AE objective.
2. Fine-tune classifiers at $\alpha \in \{1\%, 5\%, 10\%, 100\%\}$ labeled.
3. Compare to supervised-from-scratch at each $\alpha$.

```python
# Pseudocode: label efficiency experiment
for alpha in [0.01, 0.05, 0.1, 1.0]:
    D_L = subsample_labels(full_dataset, fraction=alpha)
    acc_scratch = train_from_scratch(D_L)
    acc_pretrain = finetune(pretrained_model, D_L)
    print(alpha, acc_scratch, acc_pretrain)
```

---

## Tradeoff Summary

| Condition | Pretrain ROI | Recommended approach |
|-----------|--------------|----------------------|
| $<$1000 labels, large unlabeled pool | High | In-domain SSL or DAE |
| Full ImageNet labels in-domain | Low | Supervised from scratch |
| Cross-domain (satellite) | High | Domain-specific contrastive |
| Tabular, 50 features | Low | Gradient boosting baseline |

Hinton et al. (2006) showed layer-wise unsupervised pretraining on MNIST enabled deep supervised nets to train - historically validating the representation-learning hypothesis before ImageNet-scale supervised transfer.

---

## Connection to Course 4

Generative pretraining overlaps Course 4:

- **VAE / GAN pretrain** ([Chapters 03-04](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - learn data manifold then classify
- **Diffusion pretraining** ([Chapter 08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - representation in U-Net encoder for downstream
- **CLIP** ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - image-text contrastive pretraining at scale

Energy-based models ([Chapter 07](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) pretrain unnormalized density for later fine-tuning.

---

## Common Pitfalls

1. **Pretrain/fine-tune domain mismatch** - ImageNet features fail on X-rays without adaptation.
2. **Skipping fine-tune** - linear probe only underestimates transfer potential.
3. **Too aggressive LR after pretrain** - destroys pretrained features; use smaller LR for backbone.
4. **Assuming historical DBN methods are SOTA** - use modern SSL unless studying history.
5. **Ignoring compute** - contrastive SSL needs large batches and augmentations.

---

## Pretraining Decision Flowchart (Text)

```
Many unlabeled + few labels?
  yes → In-domain SSL/AE pretrain → fine-tune
  no  → Enough in-domain labels?
          yes → Supervised from scratch or public checkpoint
          no  → Transfer from closest public model + fine-tune
```

Document $\alpha$ (label fraction) and compute budget in every comparison table - reproducibility requirement from [Chapter 11](../chapter-11-practical-methodology/README.md).

---

## Key Takeaways

1. Unsupervised pretraining initializes representations before supervised fine-tuning.
2. Stacked AEs/RBMs historically enabled deep training; modern SSL replaced them at scale.
3. Contrastive and masked prediction are dominant modern pretraining objectives.
4. Value peaks with label scarcity and domain-specific unlabeled data.
5. Fine-tuning strategy (LR, layers frozen) determines transfer success.

---

## Reflection Questions

1. Why did ImageNet supervised pretraining temporarily reduce interest in RBMs?
2. How is InfoNCE related to mutual information?
3. What SDAE layer-wise step corresponds to in MAE?
4. When would you freeze pretrained layers vs full fine-tune?
5. How does CLIP pretraining differ from SimCLR?
6. Plot label efficiency: what axis labels and baselines are mandatory?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks.
- Chen, T., et al. (2020). A simple framework for contrastive learning of visual representations (SimCLR).
- Course 4 - [Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)

---

**Previous:** [Section 15.3 - Depth and Hierarchy](./section-03-depth-and-hierarchy.md)  
**Next:** [Section 15.5 - Transfer Learning](./section-05-transfer-learning.md)



