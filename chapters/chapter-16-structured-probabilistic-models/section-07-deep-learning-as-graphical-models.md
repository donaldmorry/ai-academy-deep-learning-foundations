# Section 16.7: Deep Learning as Graphical Models

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.7  
> **Prerequisites:** [Section 16.6](./section-06-sampling-methods-preview.md); [Chapter 14 - Autoencoders](../chapter-14-autoencoders/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Neural Networks Are Factorizations Too

Deep learning models can be read as **structured probabilistic models** with neural parameterization of factors. Goodfellow highlights **Restricted Boltzmann Machines (RBMs)**, **Deep Belief Networks (DBNs)**, and connections to **autoencoders** and modern **VAEs/GANs**.

Analogy: a deep net is not a black box separate from probability - it is a particular way of wiring local factors (weights) so that global behavior (generation, classification) emerges from a graph-shaped computation.

This section makes the graphical structure explicit for historical and modern generative architectures.

---

## Restricted Boltzmann Machine (RBM)

Bipartite undirected model - visible $v \in \{0,1\}^n$, hidden $h \in \{0,1\}^m$, no within-layer edges:

$$
E(v, h) = -b^\top v - c^\top h - v^\top W h
$$
> **Readable form:** Energy sums biases on visible and hidden units plus pairwise interactions W between every visible-hidden pair.

$$
p(v, h) = \frac{1}{Z} \exp(-E(v, h))
$$
> **Readable form:** Boltzmann distribution over (v,h) - partition function Z sums over all configurations.

**Conditional independence** (layer structure):

$$
p(h \mid v) = \prod_j p(h_j \mid v), \quad p(v \mid h) = \prod_i p(v_i \mid h)
$$
> **Readable form:** Given v, hidden units are independent; given h, visible units are independent - enables block Gibbs sampling.

$$
p(h_j = 1 \mid v) = \sigma(c_j + W_{j,:} v)
$$
> **Readable form:** Hidden unit j activates with sigmoid of bias plus weighted visible input - mean-field inference in one step.

---

## Training RBMs: Contrastive Divergence

Log-likelihood gradient w.r.t. W involves **positive phase** (data) and **negative phase** (model samples):

$$
\frac{\partial \log p(v)}{\partial W} = \mathbb{E}_{p_{\text{data}}(h \mid v)}[v h^\top] - \mathbb{E}_{p_{\text{model}}(v,h)}[v h^\top]
$$
> **Readable form:** Increase weights where data and hidden co-occur; decrease where model fantasizes co-activation - intractable negative phase approximated by short Gibbs chain.

**CD-k**: start from data, run k Gibbs steps, treat result as negative sample. Connects to [Course 4, Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md).

```python
import torch
import torch.nn as nn

class RBM(nn.Chapter):
    def __init__(self, n_vis, n_hid):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_hid, n_vis) * 0.01)
        self.b = nn.Parameter(torch.zeros(n_vis))
        self.c = nn.Parameter(torch.zeros(n_hid))

    def sample_h(self, v):
        p = torch.sigmoid(v @ self.W.t() + self.c)
        return (torch.rand_like(p) < p).float(), p

    def sample_v(self, h):
        p = torch.sigmoid(h @ self.W + self.b)
        return (torch.rand_like(p) < p).float(), p

    def cd1(self, v0):
        h0, ph0 = self.sample_h(v0)
        v1, _ = self.sample_v(h0)
        h1, ph1 = self.sample_h(v1)
        pos = v0.t() @ ph0
        neg = v1.t() @ ph1
        return pos - neg  # gradient proxy for W
```

---

## Deep Belief Network (DBN)

Stack RBMs: train RBM1 on data; treat hidden as input to RBM2; repeat. **Unroll** into directed generative model:

$$
p(v, h^{(1)}, h^{(2)}) = p(h^{(2)}) p(h^{(1)} \mid h^{(2)}) p(v \mid h^{(1)})
$$
> **Readable form:** Top-down directed sampling after greedy RBM pretraining - historical deep unsupervised pipeline ([Chapter 15, Section 4](../chapter-15-representation-learning/section-04-unsupervised-pretraining.md)).

Fine-tune with **wake-sleep** or supervised backprop on labels. Largely superseded by end-to-end training but illustrates **layer-wise graphical factorization**.

---

## Autoencoders as Graphical Models

Deterministic AE: $h = f(x)$, $\hat{x} = g(h)$ - not a proper latent variable model unless noise added.

**Denoising AE** approximates score of $p(x)$; **VAE** adds explicit latents:

$$
p(z) p_\theta(x \mid z), \quad q_\phi(z \mid x)
$$
> **Readable form:** VAE is directed BN with inference network q - see [Course 4, Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md) and [Section 14.7](../chapter-14-autoencoders/section-07-from-autoencoders-to-vaes.md).

| Model | Graph type | Latent inference |
|-------|------------|------------------|
| RBM | Undirected bipartite | Gibbs / mean-field |
| DBN | Hybrid stacked | Top-down sample |
| VAE | Directed | Amortized q(z|x) |
| GAN | Implicit directed z→x | No encoder (unless extended) |

---

## Worked Example: RBM One-Step Reconstruction

Given visible $v$, alternate mean-field expectations:

$$
\mathbb{E}[h \mid v] = \sigma(Wv + c), \quad \mathbb{E}[v' \mid h] = \sigma(W^\top h + b)
$$
> **Readable form:** One Gibbs half-step reconstructs visible - reconstruction error parallels autoencoder anomaly scores ([Section 14.6](../chapter-14-autoencoders/section-06-autoencoder-applications.md)).

**DBM vs DBN:** DBM keeps undirected layers (harder inference); DBN unrolls to directed generative model after RBM pretrain - fast top-down sample, approximate upward inference.

---

## Tradeoff Summary

| Model | Explicit p(x)? | Inference | Sample quality |
|-------|------------------|-----------|----------------|
| RBM | Approx (CD) | Gibbs | Moderate |
| DBN | Directed approx | Wake-sleep | Moderate |
| VAE | ELBO | Amortized | Often blurry |
| GAN | Implicit | None native | Often sharp |

Hinton's RBM pretraining (2006-2012) showed **undirected** energy learning could initialize **directed** deep nets - the historical bridge from Chapter 16 to Chapter 15 representation learning.

---

## Sigmoid Belief Networks

Fully directed binary layers:

$$
p(h_i = 1 \mid \mathrm{Pa}(h_i)) = \sigma\left(\sum_{j \in \mathrm{Pa}(i)} W_{ij} h_j + b_i\right)
$$
> **Readable form:** Each unit Bernoulli given parents with sigmoid probability - ancestral sampling straightforward; inference hard.

Neural autoregressive models (PixelCNN) use **ordered** directed factorization with neural conditionals - tractable likelihood.

---

## Connection to Course 4

This section is the bridge to Course 4 generative chapters:

- **VAEs** ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - replace Gibbs with variational inference
- **GANs** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - implicit model, adversarial training instead of CD
- **EBMs** ([Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) - generalize RBM energy functions
- **Diffusion** ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - Markov chain over noise levels
- **Multimodal** ([Chapter 13 - Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - joint graphical structure over modalities

---

## Common Pitfalls

1. **Treating RBM as generative at visible layer only** - need Gibbs mixing for good samples.
2. **CD-k with k=0** - unstable training; use at least CD-1.
3. **Confusing DBN pretrain with modern SSL** - different objectives and scale.
4. **Ignoring intractable Z in RBM likelihood** - cannot report exact $p(v)$ without MCMC.
5. **Stacking untrained RBMs** - layer-wise training required for DBN justification.

---

## Key Takeaways

1. RBMs are bipartite undirected graphical models with tractable conditionals.
2. Contrastive divergence approximates RBM likelihood gradient via short Gibbs chains.
3. DBNs stack RBMs into directed generative models with layer-wise pretraining.
4. VAEs and GANs reparameterize the same generative goals with different inference/sampling.
5. Reading deep nets as graphical models clarifies independence, sampling, and training objectives.

---

## Reflection Questions

1. Draw RBM as factor graph with visible and hidden layers.
2. Why are hidden units independent given v in RBM?
3. What does CD-1 negative phase approximate?
4. Compare DBN generative sampling to VAE sampling.
5. How is PixelCNN factorization directed?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Hinton, G. E., Osindero, S., & Teh, Y. W. (2006). A fast learning algorithm for deep belief nets.
- Course 4 - [Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)

---

**Previous:** [Section 16.6 - Sampling Methods Preview](./section-06-sampling-methods-preview.md)  
**Next:** [Section 16.8 - Structured Models in Practice](./section-08-structured-models-in-practice.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
