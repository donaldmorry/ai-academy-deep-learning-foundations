# Section 9.9: Transfer Learning

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.14  
> **Prerequisites:** [Section 9.8](./section-08-modern-variants.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Standing on ImageNet's Shoulders

Training a deep [convolutional network](../../GLOSSARY.md#neural-network) from scratch requires massive labeled data and compute. **Transfer learning** reuses weights pretrained on a large source task (typically ImageNet classification) as initialization for a **target** task with fewer labels - flowers, medical scans, satellite imagery.

Goodfellow frames transfer as exploiting **shared low-level features**: early layers detect edges, textures, and color blobs useful across vision domains. Only later layers specialize to object categories.

---

## Two Transfer Strategies

### Feature Extraction (Frozen Backbone)

Freeze all convolutional layers; train only a new **classifier head** on pooled features.

$$
\hat{y} = W_{\text{head}} \cdot \text{Pool}(\text{CNN}_{\text{frozen}}(x)) + b
$$
> **Readable form:** Pass image through frozen CNN, pool spatial map to vector, train linear/MLP head.

**When:** Very small target dataset (hundreds of images); risk of overfitting if you unfreeze too much.

### Fine-Tuning (Partial or Full Unfreeze)

Unfreeze some or all layers; continue training with **smaller learning rate** on backbone than head.

| Layer group | Typical LR |
|-------------|------------|
| New head | $10^{-3}$ |
| Top conv blocks | $10^{-4}$ |
| Early conv blocks | $10^{-5}$ or frozen |

**When:** Target domain is related to source but not identical; thousands+ labeled target images.

---

## Why Smaller LR on Pretrained Layers

Early layers already encode general features. Large updates **destroy** pretrained filters ("catastrophic forgetting" of useful representations). The head starts random and needs larger steps to converge quickly.

**Discriminative fine-tuning:** layer-wise decreasing learning rates from head to input.

---

## Domain Gap

| Source → Target | Transfer quality |
|-----------------|------------------|
| ImageNet → pets | Excellent |
| ImageNet → medical X-ray | Moderate - texture differs |
| ImageNet → satellite | Moderate - scale and spectrum differ |
| ImageNet → text | N/A - use NLP pretraining |

Large domain gap may require unfreezing more layers or training longer - or pretraining on an intermediate domain.

---

## PyTorch Transfer Learning Pattern

```python
import torch.nn as nn
import torchvision.models as models

def build_transfer_model(num_classes, freeze_backbone=True):
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False
    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, num_classes)
    return backbone

# Fine-tuning: unfreeze layer4 with smaller LR in optimizer param groups
```

[Course 1, Chapter 10](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md) covers operational CNN training; this section explains **why** transfer works.

---

## Transfer Beyond Classification

| Task | Transfer approach |
|------|-------------------|
| Detection | Pretrained backbone + detection head (Faster R-CNN) |
| Segmentation | Encoder from ImageNet + decoder (U-Net, DeepLab) |
| NLP | BERT/GPT weights - same principle, different modality |

Generative models ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)) also use pretrained encoders in GANs and diffusion U-Nets.

---

## Negative Transfer

When source and target are **misaligned**, pretraining can **hurt** - worse than training from scratch. Always compare:

1. Train from scratch (small LR, long schedule)
2. Frozen backbone + head
3. Full fine-tuning

Report validation curves for all three in experiment logs ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Data Requirements Heuristic

| Target labels | Suggested strategy |
|---------------|-------------------|
| < 500 | Frozen backbone + heavy augmentation |
| 500-10k | Fine-tune top layers |
| > 10k | Full fine-tune or train from scratch |

These are rules of thumb - always validate on your domain.

---

## Linear Probing vs Fine-Tuning

**Linear probing** trains only the final layer while backbone is frozen - fastest diagnostic of whether pretrained features are useful. If linear probe beats chance but full fine-tune wins by large margin, intermediate layers need adaptation.

Report both in papers and internal benchmarks for transparency.

---

## Layer-wise Unfreezing Schedule

Progressive unfreezing (Howard & Ruder, ULMFiT):

1. Train head only for $N$ epochs
2. Unfreeze top block; train with small LR
3. Gradually unfreeze deeper blocks

Reduces early disruption of pretrained filters compared to unfreezing everything at once.

---

## Lab Connection

**Lab 09** asks you to fine-tune a pretrained ResNet on a small custom dataset and compare to training from scratch. Measure:

- Time to convergence
- Peak validation accuracy
- Number of trainable parameters each phase

Document domain similarity between source (ImageNet) and your target data.

---

## torchvision Weights API

```python
from torchvision.models import ResNet18_Weights
model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
preprocess = ResNet18_Weights.IMAGENET1K_V1.transforms()
```

Use `weights.transforms()` for correct normalization - mismatched preprocessing silently degrades transfer performance.

Always compare transfer against a **from-scratch baseline** on the same data split before claiming improvement.

---

## NumPy: Feature Extraction Pipeline

```python
import numpy as np

def extract_features(backbone_fn, images):
    """Simulate frozen backbone: returns (N, D) feature matrix."""
    return np.stack([backbone_fn(img).flatten() for img in images])

def train_linear_head(features, labels, lr=0.01, epochs=100):
    """Binary logistic regression on extracted features."""
    N, D = features.shape
    w = np.zeros(D)
    b = 0.0
    for _ in range(epochs):
        logits = features @ w + b
        probs = 1 / (1 + np.exp(-logits))
        grad_w = features.T @ (probs - labels) / N
        grad_b = (probs - labels).mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b

# Toy: 50 images, 128-d frozen features, binary labels
np.random.seed(0)
N = 50
features = np.random.randn(N, 128)
labels = (features[:, 0] + features[:, 1] > 0).astype(float)
w, b = train_linear_head(features, labels)
preds = (1 / (1 + np.exp(-(features @ w + b))) > 0.5).astype(float)
print(f"Linear probe accuracy: {(preds == labels).mean():.2%}")
```

---

## Key Takeaways

1. Transfer learning reuses pretrained low-level visual features.
2. Feature extraction freezes backbone; fine-tuning adapts some or all layers.
3. Use smaller learning rates on pretrained layers than on new heads.
4. Domain gap determines how much adaptation is needed.
5. Compare transfer strategies against from-scratch baselines.

---

## Reflection Questions

1. Why do early conv layers transfer better than late layers?
2. When would freezing the entire backbone fail?
3. What is negative transfer?
4. How would you set optimizer param groups for fine-tuning ResNet?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, §9.14. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Yosinski, J., et al. (2014). How transferable are features in deep neural networks? [https://arxiv.org/abs/1411.1792](https://arxiv.org/abs/1411.1792)
- Course 1 - [CNNs](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md)

---

**Next:** [Chapter 10 - Sequence Modeling](../chapter-10-sequence-modeling/README.md)



