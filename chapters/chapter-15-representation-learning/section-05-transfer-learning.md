# Section 15.5: Transfer Learning

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15.5  
> **Prerequisites:** [Section 15.4](./section-04-unsupervised-pretraining.md); [Chapter 09 - Convolutional Networks](../chapter-09-convolutional-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Borrowing Features from Another Task

**Transfer learning** reuses a model trained on a **source** task/domain to improve performance on a **target** task with limited data. The pretrained network supplies representation $f(x)$; the target task learns $g(f(x))$.

Analogy: a chef trained in French cuisine adapts faster to Belgian cooking than a novice - knife skills and sauce techniques transfer; only local recipes need learning.

Goodfellow distinguishes **feature extraction** (freeze $f$, train only $g$) vs **fine-tuning** (update all or part of $f$ jointly with $g$).

---

## Feature Extraction vs Fine-Tuning

| Strategy | Trainable params | When to use |
|----------|------------------|-------------|
| Feature extraction | Classifier head $g$ only | Tiny target set, similar source |
| Partial fine-tune | Last $k$ layers + $g$ | Moderate shift |
| Full fine-tune | All $\theta$ | Large target set or big domain gap |

$$
\hat{y} = g_\psi(f_\theta(x))
$$
> **Readable form:** Target prediction composes pretrained features f with new head g - θ frozen or updated with smaller learning rate.

**Learning rate discipline**: $\text{lr}_\theta \ll \text{lr}_\psi$ when fine-tuning - preserve generic low-level features, adapt high-level semantics.

```python
import torch.optim as optim

backbone = load_pretrained_resnet()
head = nn.Linear(512, num_target_classes)

for p in backbone.parameters():
    p.requires_grad = False  # feature extraction

opt = optim.Adam(head.parameters(), lr=1e-3)

# Fine-tune: unfreeze last block
for p in backbone.layer4.parameters():
    p.requires_grad = True
opt = optim.Adam([
    {"params": backbone.layer4.parameters(), "lr": 1e-4},
    {"params": head.parameters(), "lr": 1e-3},
])
```

---

## Domain Adaptation

**Covariate shift**: $p_{\text{source}}(x) \neq p_{\text{target}}(x)$ but conditional $p(y \mid x)$ similar. Techniques:

- **Fine-tune** on target labels
- **Domain adversarial training** - confuse domain classifier
- **Self-training** on target pseudo-labels

**Label space shift**: different classes - reuse low-level $f$, replace $g$ entirely.

| Shift type | Example | Strategy |
|------------|---------|----------|
| Covariate | Photo → sketch | Augment + fine-tune |
| Label | ImageNet → medical 5-class | New head, partial FT |
| Modal | RGB → depth | Early layers shared if aligned |

---

## Catastrophic Forgetting

**Fine-tuning** on target data can **erase** source task performance - weights drift to forget rare source patterns.

$$
\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}_{\text{target}} \quad \Rightarrow \quad \mathcal{L}_{\text{source}} \uparrow
$$
> **Readable form:** Optimizing only target loss degrades source performance - neural weights overwritten.

Mitigations:

- **Elastic Weight Consolidation (EWC)** - penalize change to important weights
- **Replay** - mix source mini-batches during fine-tune
- **Adapter layers** - small task-specific chapters, freeze backbone
- **Lower LR + early stopping** on target

Multi-task learning trains joint objective on source and target when both labels available.

---

## Negative Transfer

Transfer can **hurt** when source and target mismatch:

- Text classifier pretrained on news fails on clinical notes without adaptation
- High-level ImageNet features emphasize object classes irrelevant to satellite segmentation

Diagnose with **linear probe on frozen features** vs **train from scratch** - if probe loses, features may misalign.

---

## Fine-Tuning Learning Rate Schedule

Common **discriminative fine-tuning** pattern - later layers adapt faster than early layers:

$$
\theta_\ell \leftarrow \theta_\ell - \eta_\ell \nabla_{\theta_\ell} \mathcal{L}, \quad \eta_{\ell} = \eta_{\max} \cdot \gamma^{L-\ell}
$$
> **Readable form:** Layer ℓ uses learning rate scaled by γ raised to power (L−ℓ) - early layers get smaller η, late layers larger.

| Layer block | Typical LR multiplier | Rationale |
|-------------|----------------------|-----------|
| Early conv (edges) | $0.1\times$ base | Generic low-level filters |
| Mid blocks | $0.5\times$ base | Partial adaptation |
| Head / last block | $1.0\times$ base | Task-specific semantics |

**Cosine decay** or **linear warmup** after initial epochs stabilizes full fine-tune on small targets.

---

## Worked Example: Two-Stage Transfer Protocol

1. **Stage A (feature extraction):** Freeze backbone 10 epochs; train head only - establish baseline.
2. **Stage B (partial FT):** Unfreeze last block; $\eta_{\text{backbone}} = 10^{-4}$, $\eta_{\text{head}} = 10^{-3}$.
3. **Stage C (optional full FT):** All layers; reduce backbone LR further if val loss diverges.

Monitor **source task accuracy** if dual-task (EWC/replay) required - catastrophic forgetting metric:

$$
\Delta_{\text{source}} = \mathrm{Acc}_{\text{source}}^{\text{before}} - \mathrm{Acc}_{\text{source}}^{\text{after FT}}
$$
> **Readable form:** Forgetting severity equals source accuracy drop after target fine-tuning.

---

## Tradeoff Summary

| Target data | Source similarity | Strategy |
|-------------|-------------------|----------|
| 50 examples, similar domain | High | Freeze + train head |
| 5k examples, moderate shift | Medium | Partial FT, small backbone LR |
| 100k examples, large shift | Low | Full FT + strong augmentation |
| Must retain source skill | Any | Adapters / EWC / replay |

**Negative transfer check:** if $\mathrm{Acc}_{\text{scratch}} > \mathrm{Acc}_{\text{transfer}}$ on target validation, source weights hurt - reduce backbone LR, change source checkpoint, or train adapters only.

---

## Connection to Course 4

Generative pretrained models transfer representations:

- **CLIP** ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - zero-shot classification via text prompts
- **Stable Diffusion encoder** ([Chapter 08 - Diffusion](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - U-Net features for editing tasks
- **GAN discriminators** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - feature extraction for style transfer

VAE encoders ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) transfer latents for semi-supervised classification ([Section 15.6](./section-06-semi-supervised-learning.md)).

---

## Common Pitfalls

1. **Full fine-tune on 50 examples** - catastrophic overfit and forgetting.
2. **Wrong input normalization** - pretrained weights expect ImageNet mean/std.
3. **Head learning rate too low** - random head never catches up.
4. **Ignoring class imbalance** on target - head biased to frequent class.
5. **Assuming transfer is free** - always compare to from-scratch baseline.

---

## Transfer Checklist

| Step | Action |
|------|--------|
| 1 | Match preprocessing to source model |
| 2 | Linear probe frozen backbone on target val |
| 3 | Train head only → partial FT → full FT ablation |
| 4 | Log source-task accuracy if dual deployment |
| 5 | Report best strategy with confidence intervals |

---

## Key Takeaways

1. Transfer learning reuses pretrained $f(x)$ for new tasks via feature extraction or fine-tuning.
2. Freeze backbone for tiny datasets; partial/full fine-tune with small LR for larger shifts.
3. Domain adaptation addresses covariate shift between source and target inputs.
4. Catastrophic forgetting requires replay, adapters, or regularization when retaining source skill.
5. Negative transfer possible - validate with probes and baselines.

---

## Reflection Questions

1. Why use smaller LR for backbone than head during fine-tuning?
2. Design an experiment detecting negative transfer.
3. How do adapter layers reduce forgetting?
4. When is feature extraction strictly better than fine-tuning?
5. How does CLIP enable transfer without target labels?
6. Define $\Delta_{\text{source}}$ and when EWC is worth the complexity.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Yosinski, J., et al. (2014). How transferable are features in deep neural networks?
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks (EWC).
- Course 4 - [Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)

---

**Previous:** [Section 15.4 - Unsupervised Pretraining](./section-04-unsupervised-pretraining.md)  
**Next:** [Section 15.6 - Semi-Supervised Learning](./section-06-semi-supervised-learning.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
