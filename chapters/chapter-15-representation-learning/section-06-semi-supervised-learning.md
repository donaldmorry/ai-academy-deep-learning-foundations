# Section 15.6: Semi-Supervised Learning

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15.6  
> **Prerequisites:** [Section 15.5](./section-05-transfer-learning.md); [Chapter 03 - Probability](../chapter-03-probability-information-theory/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Labels Are Expensive; Data Are Not

**Semi-supervised learning (SSL)** uses a small labeled set $\mathcal{D}_L = \{(x_i, y_i)\}$ and large unlabeled set $\mathcal{D}_U = \{x_j\}$ to learn better representations and classifiers than labels alone allow.

Goodfellow organizes approaches around **generative modeling** (model $p(x,y)$ or $p(x)$), **consistency regularization** (predictions stable under perturbation), and connections to **entropy minimization** and **pseudo-labeling**.

Analogy: learning a language with a phrasebook (labels) plus immersion in native speech (unlabeled) - grammar rules alone are slow; exposure to structure accelerates fluency.

---

## Generative Semi-Supervised Learning

Joint model:

$$
p(x, y) = p(y) \, p(x \mid y)
$$
> **Readable form:** Model class prior and class-conditional density - unlabeled x updates $p(x)$ via marginalization over $y$.

**Naive Bayes** with EM: treat missing labels as latent; E-step assigns soft $p(y \mid x)$; M-step updates class conditionals.

Deep variant: **VAE + classifier** - encoder $q(z \mid x)$, decoder $p(x \mid z)$, classifier $p(y \mid z)$. Unlabeled points train reconstruction; labeled points also train classification. See [Course 4, Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md).

$$
\mathcal{L} = \mathcal{L}_{\text{sup}}(y \mid x) + \lambda \mathcal{L}_{\text{unsup}}(x)
$$
> **Readable form:** Combined supervised classification loss and unsupervised reconstruction or density loss on all data.

---

## Consistency Regularization

**Assumption**: decision boundary should lie in **low-density regions** - perturbations of $x$ should not flip predictions.

$$
\mathcal{L}_{\text{cons}} = \mathbb{E}_{x, \epsilon}\left[ d\big(f(x), f(\mathrm{augment}(x))\big) \right]
$$
> **Readable form:** Penalize disagreement between model outputs on original and augmented versions of same input - Π-model, Mean Teacher, FixMatch.

| Method | Mechanism |
|--------|-----------|
| Π-model | Same net, two dropout masks |
| Mean Teacher | EMA teacher targets student |
| FixMatch | Weak aug pseudo-label + strong aug consistency |

```python
import torch.nn.functional as F

def consistency_loss(logits1, logits2):
    p1 = F.softmax(logits1, dim=-1)
    p2 = F.softmax(logits2, dim=-1)
    return F.mse_loss(p1, p2)  # or KL(p1 || p2)

# total = sup_loss(labeled) + lambda_u * consistency(unlabeled)
```

---

## Pseudo-Labeling and Self-Training

1. Train on labeled data.
2. Predict $\hat{y}$ on unlabeled $x$ where confidence $> \tau$.
3. Retrain on labeled + high-confidence pseudo-labeled.

Risk: **confirmation bias** - errors reinforce. FixMatch uses strong augmentations so student must match teacher on hard views.

**Entropy minimization**: encourage sharp predictions on unlabeled data:

$$
\mathcal{L}_{\text{ent}} = - \sum_c p(y=c \mid x) \log p(y=c \mid x)
$$
> **Readable form:** Push unlabeled predictions toward low entropy (confident) - but can collapse without consistency constraints.

---

## Manifold and Cluster Assumptions

SSL works when:

1. **Manifold assumption** - data lie on low-dimensional structure ([Section 15.7](./section-07-manifold-learning.md))
2. **Cluster assumption** - class boundaries avoid dense regions
3. **Smoothness** - nearby points share labels

Violations: two classes interleaved on same manifold region - SSL fails without strong inductive bias.

---

## Kingma M1 / M2 Semi-Supervised VAE (Preview)

**M1 model:** VAE on unlabeled data - $\mathcal{L}_{\text{VAE}}$.

**M2 model:** Add classifier $p(y \mid z)$ in latent space:

$$
\mathcal{L} = \mathbb{E}_{q(z|x,y)}[\log p(x|z)] + \mathbb{E}_{q(z|x,y)}[\log p(y|z)] - \mathrm{KL}(q(z|x,y) \| p(z))
$$
> **Readable form:** Labeled points condition both encoder and decoder on y; unlabeled points integrate over y or use M1-style $q(z|x)$ - generative SSL in one graphical model.

Full treatment in [Course 4, Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md).

---

## Worked Example: Π-Model on CIFAR-10 with 4000 Labels

Standard benchmark: 4000 labeled + 46000 unlabeled images.

$$
\mathcal{L} = \underbrace{\frac{1}{|\mathcal{D}_L|}\sum_{(x,y)\in\mathcal{D}_L} \mathrm{CE}(f(x), y)}_{\text{supervised}} + \lambda_u \underbrace{\frac{1}{|\mathcal{D}_U|}\sum_{x\in\mathcal{D}_U} \|f(\mathrm{aug}_1(x)) - f(\mathrm{aug}_2(x))\|^2}_{\text{consistency}}
$$
> **Readable form:** Cross-entropy on labeled subset plus MSE between two augmented views on unlabeled - classic Π-model.

| Hyperparameter | Typical value | Effect |
|----------------|---------------|--------|
| $\lambda_u$ | 1-100 (ramped) | Balance unlabeled signal |
| Aug strength | Weak vs strong (FixMatch) | Hardness of consistency target |
| Ramp-up epochs | 5-30 | Avoid early noise domination |

---

## Tradeoff Summary

| Method | Needs generative model? | Scales to images? | Failure mode |
|--------|-------------------------|-------------------|--------------|
| Generative SSL (M2 VAE) | Yes | Moderate | Blurry $p(x)$ |
| Π-model / Mean Teacher | No | Yes | Collapse if no aug |
| FixMatch | No | Yes | Bad pseudo-labels |
| Pseudo-label | No | Yes | Confirmation bias |

Goodfellow notes **consistency regularization** often outperforms explicit generative $p(x)$ when modeling high-dimensional images - manifold and invariance assumptions without tractable density estimation.

---

## Connection to Course 4

Generative SSL connects to Course 4:

- **VAE semi-supervised** ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - M1 + M2 Kingma models
- **GAN feature matching** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - discriminator structure for class boundaries
- **Diffusion representations** ([Chapter 08 - Diffusion](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - pretrained encoders + few labels
- **Multimodal alignment** ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - image unlabeled, text labels weakly paired

Energy models ([Chapter 07 - EBMs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) define density low on boundaries by construction.

---

## Common Pitfalls

1. **Treating unlabeled as labeled with wrong loss** - need unsupervised or consistency term.
2. **Pseudo-label threshold too low** - noise amplification.
3. **No augmentation** - consistency trivially satisfied by constant predictor.
4. **Class imbalance in labeled set** - ignored in pseudo-labeling hurts minorities.
5. **Evaluating on labeled train only** - SSL gains show on test with scarce labels protocol.

---

## SSL Implementation Checklist

| Component | FixMatch-style default |
|-----------|------------------------|
| Weak augmentation | Horizontal flip + crop |
| Strong augmentation | RandAugment / Cutout |
| Pseudo-label threshold | 0.95 confidence |
| $\lambda_u$ ramp | 0 → 1 over 5-30 epochs |
| Batch ratio labeled:unlabeled | 1:7 common on CIFAR |

Always include **fully supervised upper bound** on same architecture when reporting SSL results.

---

## Key Takeaways

1. SSL leverages unlabeled data via generative models, consistency, or pseudo-labels.
2. Generative approaches model $p(x)$ or $p(x,y)$; deep VAE hybrids are common.
3. Consistency regularization enforces stable predictions under augmentation.
4. Cluster and manifold assumptions explain when SSL helps.
5. Modern FixMatch-style pipelines dominate vision SSL benchmarks.

---

## Reflection Questions

1. Write the EM E-step for semi-supervised naive Bayes.
2. Why can entropy minimization alone cause collapse?
3. How does Mean Teacher differ from Π-model?
4. When does the cluster assumption fail?
5. How would you add SSL to a VAE from Chapter 14?
6. Why ramp $\lambda_u$ during training instead of fixing it day one?

---

## Historical Note: Generative vs Discriminative SSL

Kingma et al. (2014) semi-supervised VAE (M1/M2) showed generative $p(x \mid z,y)$ can leverage unlabeled data jointly with labels. Modern vision SSL (FixMatch, 2020) often **matches or beats** generative approaches on CIFAR with simpler consistency losses - Goodfellow's chapter presents both because the **graphical model view** clarifies assumptions (cluster, manifold) even when the winning implementation is purely discriminative.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15.6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Kingma, D. P., et al. (2014). Semi-supervised learning with deep generative models.
- Sohn, K., et al. (2020). FixMatch: Simplifying semi-supervised learning with consistency and confidence.
- Course 4 - [Variational Autoencoders](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)

---

**Previous:** [Section 15.5 - Transfer Learning](./section-05-transfer-learning.md)  
**Next:** [Section 15.7 - Manifold Learning](./section-07-manifold-learning.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
