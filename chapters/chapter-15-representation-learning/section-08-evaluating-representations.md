# Section 15.8: Evaluating Representations

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15.8  
> **Prerequisites:** [Section 15.7](./section-07-manifold-learning.md); [Chapter 11 - Practical Methodology](../chapter-11-practical-methodology/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## How Do You Know a Feature Is Good?

Representation learning lacks a single universal metric - quality is **task-relative**. Goodfellow surveys **linear probes**, **visualization**, **downstream transfer**, and **generative metrics** as complementary evaluation tools.

Analogy: judging a map by whether hikers reach the summit (downstream task), whether distances look locally sensible (neighbor preservation), and whether unexplored regions are blank vs fantasy (generative sanity) - no single grade captures all.

This section closes Chapter 15 with practical protocols used in research and Lab 15.

---

## Linear Probing

Train a **linear classifier** on frozen representations $h = f(x)$:

$$
\hat{y} = \mathrm{softmax}(W h + b)
$$
> **Readable form:** Only W and b train; backbone f fixed - measures how linearly separable classes are in feature space.

| Probe result | Interpretation |
|--------------|----------------|
| High accuracy | Good features for classification |
| Low accuracy, fine-tune helps | Features need nonlinear readout |
| Low even after fine-tune | Poor representation |

**Layer-wise probes** on CNNs reveal depth hierarchy - early layers edges, late layers semantics ([Section 15.3](./section-03-depth-and-hierarchy.md)).

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def linear_probe(features, labels, epochs=50, lr=1e-2):
    clf = nn.Linear(features.size(1), labels.max().item() + 1)
    opt = torch.optim.SGD(clf.parameters(), lr=lr)
    for _ in range(epochs):
        logits = clf(features)
        loss = nn.functional.cross_entropy(logits, labels)
        opt.zero_grad(); loss.backward(); opt.step()
    return (clf(features).argmax(1) == labels).float().mean().item()
```

Use **held-out** labels for probe; never report train accuracy alone.

---

## Visualization: t-SNE and UMAP

Project $h \in \mathbb{R}^d$ to 2-D for human inspection ([Section 15.7](./section-07-manifold-learning.md)). Check:

- Do classes form separated clusters?
- Are neighbors semantically similar?

**Caveats**:

- t-SNE **distances** between clusters are not meaningful
- **Hyperparameters** (perplexity) change layout dramatically
- **Stochasticity** - different seeds, different plots

Use visualization for **hypothesis generation**, not quantitative comparison.

---

## Downstream Task Transfer

Gold standard: fine-tune full model (or head) on target task and compare to baselines:

| Baseline | Purpose |
|----------|---------|
| Train from scratch | Is pretraining worth it? |
| Random init same arch | Architecture control |
| Public pretrained (ImageNet) | External reference |

Report **label efficiency curves** - accuracy vs number of labeled examples - SSL and transfer shine at low label counts ([Section 15.5](./section-05-transfer-learning.md)).

$$
\text{Score} = \mathrm{Acc}_{\text{method}} - \mathrm{Acc}_{\text{scratch}}
$$
> **Readable form:** Transfer gain equals method accuracy minus from-scratch accuracy at same label budget.

---

## Nearest-Neighbor and Retrieval Metrics

**k-NN accuracy** on frozen $h$ - nonparametric probe without training $W$:

$$
\hat{y}_i = \mathrm{mode}\{ y_j : j \in \mathrm{NN}_k(h_i) \}
$$
> **Readable form:** Classify by majority vote among k closest training representations.

**Recall@k** for retrieval: fraction of queries where true match in top-k by cosine similarity - relevant for multimodal embeddings ([Course 4, Chapter 13 - Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)).

---

## Generative and Reconstruction Metrics

For autoencoder/VAE representations:

| Metric | Measures |
|--------|----------|
| Reconstruction MSE/BCE | Information preserved |
| FID (via decoder samples) | Generative quality if decoder exists |
| ELBO | VAE density proxy |

High reconstruction alone does not imply **semantic** features - identity autoencoder reconstructs without useful $h$ for classification.

---

## Probing for Specific Properties

Targeted tests:

- **Invariance probe**: measure $\|f(x) - f(T(x))\|$ under transform $T$
- **Disentanglement metrics**: MIG, SAP (VAE latents, [Course 4 Chapter 03](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md))
- **Adversarial robustness** of $h$

Align probes with desiderata from [Section 15.1](./section-01-what-makes-a-good-representation.md).

---

## Standard Evaluation Protocol (Checklist)

Reproducible representation evaluation from Goodfellow-style methodology:

| Step | Action | Pitfall to avoid |
|------|--------|------------------|
| 1 | Split train/val/test before feature extraction | Probe on test features |
| 2 | Train representation on train only | Label leakage in SSL |
| 3 | Extract $h = f(x)$ for all splits | Augment mismatch at extract |
| 4 | Linear probe on val; select hyperparams | Tuning on test |
| 5 | Report test probe + fine-tune + label efficiency | Single metric only |

**Layer sweep:** for ResNet-50, probe after `layer1` … `layer4` - expect monotonic probe gain until saturation.

---

## Worked Example: k-NN vs Linear Probe

On features from a pretrained encoder:

$$
\mathrm{Acc}_{\text{kNN}} = \frac{1}{N_{\text{test}}}\sum_i \mathbf{1}\left[y_i = \mathrm{mode}_{j \in \mathrm{NN}_k(h_i)} y_j\right]
$$
> **Readable form:** k-NN needs no trainable weights - if k-NN high but linear probe low, clusters exist but are not linearly separable.

| k | Bias | Variance |
|---|------|----------|
| 1 | Low smoothness | High variance |
| 10 | Smoother boundaries | May blur fine classes |
| 50+ | Over-smooth | Class overlap |

Use $k=20$ on validation before reporting test k-NN.

---

## Tradeoff Summary

| Metric | Measures | Cheap? | Risk |
|--------|----------|--------|------|
| Linear probe | Separability | Yes | Misses nonlinear readout |
| k-NN | Local geometry | Yes | Slow at scale |
| Fine-tune Acc | End task | No | Confounds head training |
| t-SNE | Human intuition | Medium | Misleading distances |
| FID | Sample quality | No | Needs decoder |

---

## Connection to Course 4

Evaluation protocols transfer to generative models:

- **FID / IS** for GANs and diffusion ([Chapters 04, 08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md))
- **Zero-shot CLIP accuracy** ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md))
- **Likelihood vs sample quality** for VAEs and EBMs ([Chapters 03, 07](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md))

Representation quality and generative quality **correlate imperfectly** - always evaluate on downstream use case.

---

## Common Pitfalls

1. **Training probe on test features** - leakage; split data before extracting $h$.
2. **Tuning on test set** - report validation-only for model selection.
3. **Single metric worship** - linear probe high but fine-tune flat means limited headroom.
4. **Pretty t-SNE as proof** - confirm with quantitative downstream task.
5. **Ignoring compute fairness** - compare methods at same pretraining FLOPs.

---

## Key Takeaways

1. Representation quality is task-relative; use multiple evaluation axes.
2. Linear probes test simplicity of $p(y \mid h)$ with frozen features.
3. Downstream transfer with label-efficiency curves is the practical gold standard.
4. t-SNE/UMAP aid exploration but mislead if over-interpreted.
5. k-NN, retrieval, and generative metrics complement classification probes.

---

## Reflection Questions

1. Why freeze f during linear probe?
2. Design a label-efficiency experiment for Lab 15.
3. When does high reconstruction imply poor semantic features?
4. What probe tests translation invariance quantitatively?
5. How does zero-shot CLIP evaluation differ from linear probe?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15.8. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Alain, G., & Bengio, Y. (2017). Understanding intermediate layers using linear classifier probes.
- Course 4 - [Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)
- Lab - [Lab 15: Transfer Learning Study](./section-lab-15-representation-learning.md)

---

**Previous:** [Section 15.7 - Manifold Learning](./section-07-manifold-learning.md)  
**Next:** [Chapter 16 - Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md) · [Section 16.1](../chapter-16-structured-probabilistic-models/section-01-graphical-model-notation.md)
