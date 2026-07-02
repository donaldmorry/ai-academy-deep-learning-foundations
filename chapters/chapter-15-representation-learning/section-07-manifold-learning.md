# Section 15.7: Manifold Learning

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15.7  
> **Prerequisites:** [Section 15.6](./section-06-semi-supervised-learning.md); [Chapter 14 - Autoencoders](../chapter-14-autoencoders/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Data Live on Thin Sheets in High-Dimensional Space

The **manifold hypothesis** asserts that high-dimensional natural data (images, speech) concentrate near a **low-dimensional manifold** $\mathcal{M}$ embedded in ambient space $\mathbb{R}^n$. Intrinsic dimension $d \ll n$ - a 1M-pixel image may lie near a 20-dimensional manifold of "face variations."

Analogy: Earth's surface is 2-D embedded in 3-D space; you navigate with latitude/longitude, not x/y/z freely. Pixel space is mostly empty; valid images occupy a thin crust.

Goodfellow connects manifold learning to **denoising autoencoders** ([Section 14.3](../chapter-14-autoencoders/section-03-denoising-autoencoders.md)), **contractive AEs**, and classical methods (Isomap, LLE, t-SNE).

---

## Manifolds and Tangent Spaces

Locally, manifold $\mathcal{M}$ looks like $\mathbb{R}^d$. **Tangent space** $T_x \mathcal{M}$ at point $x$ spans directions that stay on manifold to first order:

$$
x + \epsilon v \approx \text{on } \mathcal{M} \quad \text{for small } \epsilon, \; v \in T_x \mathcal{M}
$$
> **Readable form:** Small steps along tangent directions remain on the data manifold; off-tangent steps leave it.

**Tangent distance**: distance measured along manifold geodesics, not Euclidean chord through empty space - better similarity for images differing by small pose change.

Denoising autoencoder reconstruction maps $\tilde{x}$ off manifold back to $x \in \mathcal{M}$ - learning **manifold projection**.

---

## Classical Nonlinear Embeddings

| Method | Idea | Preserves |
|--------|------|-----------|
| Isomap | Geodesic distances via graph | Global structure |
| LLE | Local linear patches | Local neighborhoods |
| t-SNE | Match pairwise similarities | Clusters (visualization) |
| UMAP | Fuzzy topological structure | Global + local |

t-SNE objective (symmetric SNE):

$$
\mathcal{L} = \mathrm{KL}(P \| Q), \quad Q_{ij} = \frac{\exp(-\|y_i - y_j\|^2)}{\sum_{k \neq \ell} \exp(-\|y_k - y_\ell\|^2)}
$$
> **Readable form:** Match high-dimensional similarity P to low-dimensional embedding similarity Q - emphasizes local neighbors.

t-SNE is for **visualization**, not production features - no out-of-sample map without extensions.

---

## Neural Manifold Learning

**Autoencoders** learn encoder $f: \mathbb{R}^n \to \mathbb{R}^d$ as coordinate chart:

$$
x \approx g(f(x)), \quad f(x) \in \mathbb{R}^d
$$
> **Readable form:** Low-dimensional code f(x) parametrizes position on learned manifold; decoder g maps back to ambient space.

**Contractive penalty** ([Section 14.4](../chapter-14-autoencoders/section-04-contractive-autoencoders.md)) suppresses off-manifold sensitivity - encoder insensitive to directions orthogonal to $T_x \mathcal{M}$.

Score matching link: denoising vector field points toward manifold ([Section 14.3](../chapter-14-autoencoders/section-03-denoising-autoencoders.md)).

```python
import torch
import torch.nn as nn

class ManifoldAE(nn.Chapter):
    """AE with optional noise for manifold projection intuition."""
    def __init__(self, ae):
        super().__init__()
        self.ae = ae

    def project(self, x_noisy):
        x_hat, z = self.ae(x_noisy)
        return x_hat, z  # x_hat ≈ nearest on learned manifold

# Train with denoising loss; use z for 2-D visualization if dim(z)=2
```

---

## Tangent Prop and Invariances

Small transformation $T_\alpha x$ (rotation by $\alpha$) traces curve on $\mathcal{M}$. Derivative $\partial T_\alpha x / \partial \alpha \big|_{\alpha=0}$ lies in tangent space - **Lie group** view of augmentations.

Learning representations invariant to nuisances = collapsing directions orthogonal to task-relevant submanifold.

---

## Manifold Assumption in SSL

Semi-supervised learning ([Section 15.6](./section-06-semi-supervised-learning.md)) assumes decision boundaries avoid **dense** manifold regions - labels constant on connected manifold patches separated by low-density gaps.

If classes **interleave** on same manifold, unlabeled data does not help without extra structure.

---

## Swiss Roll and Curvature

Classic toy manifold: 2-D sheet rolled in 3-D. **Euclidean PCA** uses a linear projection - points that are neighbors on the sheet may be far in ambient space after unrolling error.

**Isomap** preserves **geodesic** distances approximated by graph shortest paths:

$$
d_G(i,j) = \min_{\text{paths } i \to j} \sum_{\text{edges}} \|x_a - x_b\|
$$
> **Readable form:** Graph distance along k-nearest-neighbor edges approximates walking on the manifold - Isomap embeds so Euclidean distance in low-D matches geodesic in high-D.

Autoencoders learn **implicit** charts without explicit graph - trade interpretability for scalability to millions of points.

---

## Tangent Distance Classifier (Classical)

**Tangent distance** between $x$ and $x'$:

$$
d_T(x, x') = \min_{\alpha, \beta} \|x + T_x \alpha - (x' + T_{x'} \beta)\|^2
$$
> **Readable form:** Allow small moves along tangent planes at x and x' before measuring distance - invariant to local deformations (thin-plate spline intuition).

Deep networks with augmentation approximate tangent invariance without explicit $T_x$ - data-driven manifold learning.

---

## Worked Example: 2-D Latent Visualization Protocol

1. Train denoising ConvAE with `code_dim=2` on MNIST.
2. Plot $z = f(x)$ colored by digit label - check cluster separation.
3. Decode grid $z \in [-3,3]^2$ through $g(z)$ - verify smooth manifold patch.
4. Compare to t-SNE on raw pixels (usually worse class separation).

```python
import matplotlib.pyplot as plt
import numpy as np

@torch.no_grad()
def latent_grid(decoder, n=15, zrange=3.0):
    z1 = np.linspace(-zrange, zrange, n)
    z2 = np.linspace(-zrange, zrange, n)
    imgs = []
    for a in z1:
        for b in z2:
            z = torch.tensor([[a, b]], dtype=torch.float32, device=device)
            imgs.append(decoder(z).cpu().numpy())
    return np.array(imgs).reshape(n, n, 28, 28)
```

---

## Tradeoff Summary

| Method | Scales | Preserves global geometry | Differentiable chart |
|--------|--------|---------------------------|----------------------|
| t-SNE | $<$50k typical | No | No |
| UMAP | Medium | Partial | No |
| Isomap | Medium | Geodesic | No |
| Autoencoder | Large | Implicit | Yes |

---

## Connection to Course 4

Generative models explicitly model manifolds or densities:

- **VAEs** ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - smooth latent manifold with prior $p(z)$
- **GANs** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - implicit manifold via generator pushforward
- **Diffusion** ([Chapter 08 - Diffusion](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - reverse SDE from noise to data manifold
- **EBMs** ([Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) - low energy on manifold, high off-manifold

Multimodal models ([Chapter 13 - Multimodal](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) align image and text manifolds in shared embedding space.

---

## Common Pitfalls

1. **Assuming global linearity of manifold** - PCA fails on curved manifolds (Swiss roll).
2. **Over-trusting t-SNE distances** - cluster sizes misleading.
3. **Confusing intrinsic dim with PCA variance** - long tail of small eigenvalues.
4. **AE with too wide bottleneck** - learns identity, not manifold chart.
5. **Ignoring topology** - holes in manifold (e.g., annulus) need multiple charts or nonlinear AE.

---

## Key Takeaways

1. Natural data concentrate on low-dimensional manifolds in high-dimensional space.
2. Tangent spaces describe local on-manifold directions; denoising projects back to manifold.
3. Classical embeddings (Isomap, t-SNE) visualize structure; neural AEs learn parametric charts.
4. Contractive and denoising training approximate score/manifold geometry.
5. Manifold and cluster assumptions underpin semi-supervised and generative methods.

---

## Reflection Questions

1. Sketch the Swiss roll and why PCA fails.
2. How does denoising map off-manifold points?
3. What is the difference between geodesic and Euclidean distance for curved $\mathcal{M}$?
4. Why is t-SNE poor for out-of-sample embedding?
5. How does diffusion reverse noise toward the data manifold?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Tenenbaum, J. B., et al. (2000). A global geometric framework for nonlinear dimensionality reduction (Isomap).
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE.
- Course 4 - [Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)

---

**Previous:** [Section 15.6 - Semi-Supervised Learning](./section-06-semi-supervised-learning.md)  
**Next:** [Section 15.8 - Evaluating Representations](./section-08-evaluating-representations.md)



