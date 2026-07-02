# Section 15.2: Distributed Representations

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 15.2  
> **Prerequisites:** [Section 15.1](./section-01-what-makes-a-good-representation.md); [Chapter 06 - Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Many Neurons, Each Meaning Partially

A **distributed representation** encodes concepts across **many dimensions simultaneously**, with each dimension participating in many concepts. Contrast **local** (one-hot) codes: exactly one unit active, all others zero.

Analogy: a one-hot code is a single labeled drawer ("apples only"). A distributed code is a spice rack - cinnamon appears in apple pie and mulled wine; each dish uses a **blend** of spices. You need exponentially fewer spices to describe exponentially many recipes.

Goodfellow emphasizes **exponential efficiency**: $n$ binary features can represent $2^n$ distinct configurations; one-hot needs $2^n$ units for the same capacity.

---

## Local vs Distributed

| Aspect | Local (one-hot) | Distributed |
|--------|-----------------|-------------|
| Active units | 1 of $K$ | Many of $d$ |
| Similarity | Orthogonal concepts | Graded overlap |
| Generalization | None between classes | Shared subfeatures |
| Example | Word index 4271 | Word2Vec embedding |

For $K$ mutually exclusive categories, one-hot needs dimension $K$. For combinatorial structure ($K_1$ colors × $K_2$ shapes × $K_3$ sizes), one-hot needs $K_1 K_2 K_3$ - **multiplicative blowup**.

Distributed $h \in \mathbb{R}^d$ with $d \ll K_1 K_2 K_3$ can encode combinations via **nonlinear or linear composition**:

$$
h = \sigma(W x + b), \quad \text{each } h_i \text{ a soft detector of subfeature}
$$
> **Readable form:** Hidden units fire partially for shared attributes - "has fur," "four legs" contribute to both dog and cat representations.

---

## Exponential Advantage

Suppose $m$ independent binary attributes describe objects. One-hot over joint configurations requires $2^m$ entries. A distributed code with $m$ sigmoid units (one per attribute) suffices:

$$
P(\text{config}) \approx \prod_{j=1}^{m} p_j^{c_j} (1-p_j)^{1-c_j}
$$
> **Readable form:** Factorized distributed code treats attributes independently in probability - multiplicative structure in configuration space.

Depth amplifies this: deeper networks **reuse** subfeatures across concepts ([Section 15.3](./section-03-depth-and-hierarchy.md)). Shallow local codes cannot share structure without explicit feature engineering.

---

## Compositionality and Generalization

**Compositionality**: new concepts combine existing features:

$$
h_{\text{red circle}} \approx f(h_{\text{red}}, h_{\text{circle}})
$$
> **Readable form:** Representation of a novel combination built from parts seen separately - enables zero-shot-style generalization when geometry aligns.

Word embeddings illustrate: vector arithmetic $\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}$ (approximate, not magic). Shared dimensions encode gender, royalty, etc.

Neural hidden layers in MLPs and CNNs **are** distributed representations by construction - unlike sparse one-hot inputs to NLP models before embedding layers.

---

## Sparse Distributed Codes

**Sparse coding** ([Section 13.6](../chapter-13-linear-factor-models/section-06-sparse-coding.md)) and **sparse autoencoders** ([Section 14.5](../chapter-14-autoencoders/section-05-sparse-autoencoders.md)) combine:

- **Distributed**: many possible features in dictionary
- **Sparse**: few active per input

Best of both: exponential dictionary size with efficient inference per example.

$$
x \approx \sum_j a_j \phi_j, \quad \|a\|_0 \ll \text{dictionary size}
$$
> **Readable form:** Reconstruct x as sum of few basis vectors φⱼ with coefficients aⱼ - overcomplete but sparse activation pattern.

---

## Code Example: Embedding vs One-Hot

```python
import torch
import torch.nn as nn

num_tokens = 50000
embed_dim = 256

# Local: implicit in argmax after huge linear layer
linear_local = nn.Linear(num_tokens, num_tokens)  # impractical at scale

# Distributed: embedding table + shared downstream layers
embedding = nn.Embedding(num_tokens, embed_dim)
classifier = nn.Sequential(
    nn.Linear(embed_dim, 128), nn.ReLU(),
    nn.Linear(128, 10),
)

def forward(token_ids):
    h = embedding(token_ids)  # (batch, seq, embed_dim) - distributed
    return classifier(h.mean(dim=1))

# 50k one-hot -> 50k dim vs 256-d distributed per token
```

Parameter count and generalization to rare tokens favor distributed embeddings.

---

## Worked Example: Parity and Combinatorial Efficiency

Consider parity of $m$ bits - output 1 if an odd number of inputs are 1. A **lookup table** (local representation over all $2^m$ inputs) needs $2^m$ stored outputs. A distributed network can compute parity with $O(m)$ units in $O(\log m)$ layers (divide-and-conquer XOR tree):

$$
\text{parity}(x_1, \ldots, x_m) = x_1 \oplus x_2 \oplus \cdots \oplus x_m
$$
> **Readable form:** XOR combines pairs recursively - each layer merges half the bits; depth grows logarithmically with m.

This is the same **compositional** argument Goodfellow uses for depth ([Section 15.3](./section-03-depth-and-hierarchy.md)): distributed codes plus layered computation avoid exponential blowup.

| $m$ bits | One-hot / table entries | Distributed XOR-tree depth |
|----------|---------------------------|----------------------------|
| 10 | 1,024 | $\approx 4$ layers |
| 20 | 1,048,576 | $\approx 5$ layers |
| 40 | $\approx 10^{12}$ | $\approx 6$ layers |

---

## Similarity Geometry in Embedding Space

Distributed codes induce **semantic similarity** via inner products or cosine distance:

$$
\mathrm{sim}(h_a, h_b) = \frac{h_a^\top h_b}{\|h_a\| \|h_b\|}
$$
> **Readable form:** Cosine similarity measures overlap of active feature dimensions - shared subfeatures yield high similarity even when labels differ.

Contrast with one-hot: $\mathrm{sim}(e_i, e_j) = 0$ for $i \neq j$ - no generalization between categories. This geometry powers nearest-neighbor retrieval and contrastive pretraining ([Section 15.4](./section-04-unsupervised-pretraining.md)).

---

## Tradeoff Summary

| Goal | Favor distributed | Favor local one-hot |
|------|-------------------|---------------------|
| Combinatorial attributes | Yes | No - exponential tables |
| Exact category indexing | Optional embedding | Yes - unique IDs |
| Interpolation between concepts | Yes | No |
| Memory at tiny vocab | Either works | Simpler for $<$100 classes |
| Interpretable axes | Hard | N/A |

Goodfellow (Ch. 15.2) cites Hinton's 1986 result: distributed internal codes generalize combinatorial structure more sample-efficiently than localist one-hot hidden units - the empirical case for modern embedding layers.

---

## Connection to Course 4

Generative and multimodal models rely on distributed codes:

- **VAE latents** ([Chapter 03](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - continuous distributed $z$
- **GAN latent vectors** ([Chapter 04](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - $z \in \mathbb{R}^{512}$ controls many semantic attributes jointly
- **CLIP embeddings** ([Chapter 13](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - shared distributed space for vision and language

Diffusion models ([Chapter 08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) operate in pixel space but U-Net internals use distributed feature maps at each scale.

---

## Common Pitfalls

1. **Treating embedding dimensions as individually interpretable** - axes need not align with human concepts.
2. **Assuming linear arithmetic always works** - interpolation fails outside training manifold.
3. **Confusing distributed with dense one-hot** - high-dimensional but single active unit is still local.
4. **Undersized embedding dim** - loses combinatorial capacity; perplexity rises in NLP.
5. **Ignoring collapse** - contrastive training can collapse all inputs to one vector (anti-distributed).

---

## Summary Diagram: Local vs Distributed

```
Local (one-hot class 7):     [0,0,0,0,0,0,1,0,0,...]  - one bit active, orthogonal classes
Distributed (embedding):     [0.2,-0.5,0.8,...]         - many dims active, graded similarity
Sparse distributed:          [0,0.9,0,0,0.7,0,...]      - many dims possible, few active per input
```

Goodfellow's taxonomy: **localist** codes for indexing; **distributed** for generalization; **sparse distributed** for efficiency at scale ([Section 14.5](../chapter-14-autoencoders/section-05-sparse-autoencoders.md)).

---

## Key Takeaways

1. Distributed representations use many active dimensions per concept with shared subfeatures.
2. They achieve exponential efficiency over one-hot for combinatorial structure.
3. Compositionality enables generalization to novel factor combinations.
4. Sparse distributed codes combine large dictionaries with selective activation.
5. Embeddings, hidden layers, and VAE/GAN latents are distributed by design.

---

## Reflection Questions

1. How many one-hot vs binary distributed bits for $m=20$ independent attributes?
2. Why do CNN feature maps count as distributed representations?
3. When might local codes be preferable (memory, exact matching)?
4. Relate sparse AE to overcomplete distributed dictionary.
5. How does CLIP's joint embedding space use compositionality?
6. Why does distributed coding help when attributes combine multiplicatively?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Hinton, G. E. (1984). Distributed representations.
- Mikolov, T., et al. (2013). Efficient estimation of word representations in vector space.
- Course 4 - [GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)

---

**Previous:** [Section 15.1 - What Makes a Good Representation?](./section-01-what-makes-a-good-representation.md)  
**Next:** [Section 15.3 - Depth and Hierarchy](./section-03-depth-and-hierarchy.md)
