# Section 13.2: Probabilistic PCA

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 13.1  
> **Prerequisites:** [Section 13.1](./section-01-motivation-for-factor-models.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## PCA with a Noise Model

**Probabilistic PCA** (Tipping & Bishop) modifies factor analysis by tying all observation noise variances to a single $\sigma^2$:

$$
\mathbf{x} \sim \mathcal{N}(\mathbf{x}; \mathbf{b} + WW^\top, \sigma^2 I)
$$
> **Readable form:** Observations are modeled as Gaussian around a low-rank PCA structure plus isotropic noise.

Equivalently: $\mathbf{x} = W\mathbf{z} + \mathbf{b} + \sigma\mathbf{z}'$ with $\mathbf{z} \sim \mathcal{N}(0, I)$.

> **Readable form:** x is Gaussian with mean b plus low-rank covariance WW^T plus spherical noise σ²I.
---

## Relation to Standard PCA

As $\sigma \to 0$, probabilistic PCA becomes deterministic PCA: $\mathbb{E}[\mathbf{h} \mid \mathbf{x}]$ is orthogonal projection onto column space of $W$.

| Standard PCA | Probabilistic PCA |
|--------------|-------------------|
| No explicit noise | Isotropic Gaussian noise |
| Eigenvectors of covariance | EM or spectral on marginal |
| Deterministic codes | Posterior over $\mathbf{h}$ |
---

## Marginal Likelihood and EM

Parameters $W$, $\mathbf{b}$, $\sigma^2$ learned by [maximum likelihood estimation](../../GLOSSARY.md#maximum-likelihood-estimation-mle) via EM:

- **E-step:** compute $\mathbb{E}[\mathbf{h} \mid \mathbf{x}]$, $\mathbb{E}[\mathbf{h}\mathbf{h}^\top \mid \mathbf{x}]$
- **M-step:** update $W$, $\sigma^2$ to maximize expected complete-data log-likelihood

EM for factor models connects to [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md) latent-variable learning.
---

## Sharpness as σ → 0

Goodfellow warns: as $\sigma \to 0$, density becomes sharp around a hyperplane - may assign low likelihood to off-manifold data. Probabilistic PCA balances reconstruction (low $\sigma$) vs modeling noise (higher $\sigma$).

**Choosing $d$:** cross-validation on held-out log-likelihood or reconstruction error - same spirit as choosing PCA components in [Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/section-04-choosing-the-number-of-components.md).
---

## Bridge to Autoencoders

Linear autoencoder with MSE loss learns the same subspace as PCA (next chapters). Probabilistic view adds **explicit noise** and **posterior** over codes - preview of [variational autoencoders](../../GLOSSARY.md#variational-autoencoder-vae) in Course 4.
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
import numpy as np

def ppca_em(X, d, n_iter=50):
    n, dx = X.shape
    W = np.random.randn(dx, d) * 0.01
    sigma2 = 1.0
    for _ in range(n_iter):
        M = W @ W.T + sigma2 * np.eye(dx)
        Ez = X @ W @ np.linalg.inv(W.T @ W + sigma2 * np.eye(d))
        Ezz = sigma2 * np.linalg.inv(W.T @ W + sigma2 * np.eye(d)) + Ez.T @ Ez / n
        W = (X.T @ Ez) @ np.linalg.inv(Ezz * n)
        sigma2 = np.mean((X - Ez @ W.T) ** 2)
    return W, sigma2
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

1. Setting σ=0 and expecting robust density.
2. Choosing d by train error only.
3. Ignoring centering b before PCA.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Density estimation | Probabilistic PCA + EM | Deterministic PCA only |
| Flexible noise | Factor analysis (next) | Tied σ² PPCA |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| PCA theory | [Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/section-02-pca-theory-covariance-eigenvectors-and-principal-components.md) |
| EM algorithm | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md) |

---

## Key Takeaways

1. Probabilistic PCA adds isotropic noise to low-rank Gaussian model.
2. σ→0 recovers standard PCA subspace.
3. EM learns W, b, σ² via latent expectations.
4. Sharp manifolds can hurt off-manifold likelihood.
5. Connects linear autoencoders to PCA.

---

## Reflection Questions

1. How does PPCA differ from factor analysis?
2. What does E-step compute?
3. Why can small σ hurt density?
4. How choose latent dimension d?
5. Link to VAE?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.13.1 (PPCA). [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Tipping, M., & Bishop, C. (1999). Probabilistic PCA.

---

**Next:** [Section 13.3 - Factor Analysis](./section-03-factor-analysis.md)



---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
