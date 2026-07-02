# Section 7.3: Dataset Augmentation

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 7.4  
> **Prerequisites:** [Section 7.1](./section-01-regularization-strategies.md); [Course 1, Chapter 10](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Dataset augmentation** artificially expands the training set by applying label-preserving transformations. Instead of penalizing parameters, you teach the model that "a rotated cat is still a cat." This is one of the most effective regularizers for vision - often outperforming modest increases in L2 or dropout alone.

Formally, for each example $(\mathbf{x}, y)$, sample a transformation $T$ from a family $\mathcal{T}$ and train on $(T(\mathbf{x}), y)$:

$$
J(\theta) = \mathbb{E}_{(\mathbf{x}, y), T \sim \mathcal{T}} \big[ L(f(T(\mathbf{x}); \theta), y) \big]
$$
> **Readable form:** Loss = average error over original data AND random transforms of each input.

The model must learn **invariances** (or equivariances) that humans already know about the domain.

---

## Image Augmentation Transforms

| Transform | Preserves label? | Notes |
|-----------|------------------|-------|
| Horizontal flip | Usually yes (natural images) | Not for text in images |
| Small rotation (±15°) | Usually yes | Avoid for digit recognition |
| Random crop + resize | Yes | Standard for ImageNet |
| Color jitter (brightness, contrast) | Yes | Simulates lighting |
| Cutout / Random erasing | Yes | Forces context reasoning |
| Vertical flip | Rarely | Only if orientation-invariant |

**Rule:** Every transform must be something that *could* happen in the real world without changing the label. Flipping "6" and "9" digits destroys label validity.

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Validation: no random augmentation - only deterministic resize/center crop
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
```

---

## Augmentation as Regularization

Goodfellow connects augmentation to **injecting noise** into inputs ([Section 7.4](./section-04-noise-robustness.md)). The model cannot memorize exact pixel patterns because every epoch presents slightly different views.

**Effective dataset size:** If you apply 10 random transforms per image per epoch, the model sees $10N$ distinct inputs over training - without collecting $10N$ new photographs.

**Tradeoff:** Heavy augmentation slows convergence (harder examples) but improves generalization. Tune augmentation strength on validation accuracy, not training speed.

---

## Domain-Specific Augmentation

### Speech and Audio

- Time shifting, speed perturbation
- Background noise injection
- SpecAugment: mask frequency/time bins in spectrograms

### NLP and Sequences

- Synonym replacement, back-translation
- Token dropout (BERT-style)
- Random span masking

### Medical Imaging

- Careful rotation/flip (anatomy-dependent)
- Elastic deformations (simulate tissue variation)
- **Never** augment in ways that violate clinical semantics

### Tabular Data

- Less common; SMOTE for class imbalance
- Small Gaussian noise on continuous features
- Feature dropout during training

---

## Mixup and CutMix (Modern Extensions)

Beyond Goodfellow's 2016 text, these are now standard:

**Mixup** (Zhang et al.): convex combination of two examples and labels:

$$
\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda) \mathbf{x}_j, \quad \tilde{y} = \lambda y_i + (1-\lambda) y_j
$$
> **Readable form:** Mixed input = weighted blend of two images; mixed label = same blend of their labels.

$\lambda \sim \text{Beta}(\alpha, \alpha)$. Encourages linear behavior between classes - strong regularizer.

**CutMix:** paste a patch from one image onto another; label proportional to patch area. Especially effective for object localization.

---

## Test-Time Augmentation (TTA)

At inference, average predictions over multiple augmented views:

$$
\hat{y} = \frac{1}{K} \sum_{k=1}^{K} f(T_k(\mathbf{x}); \theta)
$$
> **Readable form:** Final prediction = average of model outputs on K transformed versions of the input.

TTA is **not** training regularization - it is an inference trick that often gains 0.5-2% accuracy at $K\times$ compute cost.

---

## Augmentation vs More Data

| Approach | Cost | Benefit |
|----------|------|---------|
| Collect more real data | High ($$, time) | Best if distribution matches |
| Augmentation | Low (compute only) | Good invariances, not new modes |
| Synthetic data (GANs, diffusion) | Medium-high | Can fill rare modes ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)) |

Goodfellow's methodology ([Chapter 11](../chapter-11-practical-methodology/README.md)): plot learning curves. If validation error still decreasing with more data, real data helps. If train/val gap is large with ample data, augmentation + other regularizers are the lever.

---

## Common Mistakes

1. **Augmenting validation/test sets randomly** - metrics become non-reproducible.
2. **Label-breaking transforms** - horizontal flip on "STOP" signs with text.
3. **Too aggressive crops** - object entirely cropped out; label becomes wrong.
4. **Forgetting normalization consistency** - augment before normalize, not after.
5. **Augmentation without baselines** - always compare against no-aug to measure lift.

---

## Connection to CNNs

Convolutional networks ([Chapter 09](../chapter-09-convolutional-networks/README.md)) already encode translation equivariance. Augmentation teaches **additional** invariances (scale, color, flip) that pure conv layers do not hard-code. Together they are the reason a ResNet trained on ImageNet generalizes to photos taken at different angles and lighting.

---

## Albumentations and Advanced Pipelines

Production vision pipelines often use libraries beyond `torchvision`:

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose([
    A.RandomResizedCrop(224, 224, scale=(0.7, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.5),
    A.OneOf([
        A.GaussNoise(var_limit=(10, 50)),
        A.GaussianBlur(blur_limit=3),
    ], p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
```

**Principle:** Compose transforms with probabilities; `OneOf` applies exactly one branch - useful for mutually exclusive corruptions.

---

## Augmentation Strength and Curriculum

Start with **mild** augmentation early in training; some practitioners increase strength over epochs (augmentation curriculum). Conversely, very strong augmentation from epoch 0 can slow initial convergence.

**Monitoring:** Compare validation accuracy with and without augmentation. If augmentation hurts validation, transforms may be too aggressive or label-breaking.

---

## AutoAugment and Learned Policies

**AutoAugment** (Cubuk et al.) searches over augmentation policies on a proxy dataset. **RandAugment** simplifies to two hyperparameters: number of operations $N$ and magnitude $M$. These are now defaults in many ImageNet training recipes - learned invariances outperform hand-tuned pipelines at scale.

| Method | Idea |
|--------|------|
| AutoAugment | RL search over transform sequences |
| RandAugment | Random subset of ops with fixed magnitude |
| TrivialAugment | Single random op per image - surprisingly strong |

---

## Key Takeaways

1. Augmentation expands effective training size via label-preserving transforms.
2. Every transform must respect domain semantics - wrong augmentation is worse than none.
3. Train with random augmentation; validate with deterministic preprocessing.
4. Mixup/CutMix extend classical augmentation with interpolation-based regularization.
5. Augmentation complements (does not replace) collecting more real diverse data.

---

## Reflection Questions

1. Why is random horizontal flip safe for ImageNet but dangerous for MNIST digit classification?
2. How does augmentation relate to the noise injection framework in Section 7.4?
3. When would TTA help at inference but augmentation not help during training?
4. Design an augmentation pipeline for a chest X-ray classifier. What would you avoid?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 7.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Zhang, H., et al. (2018). mixup: Beyond Empirical Risk Minimization. [https://arxiv.org/abs/1710.09412](https://arxiv.org/abs/1710.09412)
- Course 1 - [Chapter 10: CNNs](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md)

---

**Next:** [Section 7.4 - Noise Robustness](./section-04-noise-robustness.md)



