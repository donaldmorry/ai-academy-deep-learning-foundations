# Chapter 13: Linear Factor Models

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 13
> **Part:** Part III: Deep Learning Research
> **Estimated time:** 10–12 hours
> **Prerequisites:** [Chapter 12 — Applications](../chapter-12-applications/README.md); [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md)

---

## Chapter Overview

Part III opens with classical unsupervised learning: modeling data as linear combinations of latent factors. Probabilistic PCA, factor analysis, ICA, and sparse coding provide the conceptual foundation for autoencoders and generative models. You will see how matrix factorization connects to dimensionality reduction and independent component analysis.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Formulate probabilistic PCA and factor analysis as latent variable models
2. Derive the EM algorithm for factor analysis
3. Explain independent component analysis and its contrast with PCA
4. Understand sparse coding and its connection to neuroscience
5. Compare linear factor models to PCA and autoencoders
6. Identify when linear assumptions break down and nonlinear models are needed
7. Implement probabilistic PCA and visualize latent spaces

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 13.1 | [Motivation for Factor Models](./section-01-motivation-for-factor-models.md) | Latent variables; dimensionality reduction; generative view |
| 13.2 | [Probabilistic PCA](./section-02-probabilistic-pca.md) | Generative story; marginal likelihood; relation to PCA |
| 13.3 | [Factor Analysis](./section-03-factor-analysis.md) | Diagonal noise; identifiability; EM algorithm |
| 13.4 | [Independent Component Analysis](./section-04-independent-component-analysis.md) | Non-Gaussian sources; contrast functions; applications |
| 13.5 | [Slow Feature Analysis](./section-05-slow-feature-analysis.md) | Temporal slowness; stability; video applications |
| 13.6 | [Sparse Coding](./section-06-sparse-coding.md) | Overcomplete bases; L1 penalty; iterative inference |
| 13.7 | [Linear Factor Models vs Deep Models](./section-07-linear-factor-models-vs-deep-models.md) | When linear suffices; bridge to autoencoders |

**Start here:** [Section 13.1 — Motivation for Factor Models](./section-01-motivation-for-factor-models.md)

---

## Lab / Project

See also: [Lab 13](./section-lab-13-linear-factor-models.md)

**Lab 13: Factor Models on Mixed Signals**

Generate synthetic data from known latent factors. Fit PCA, probabilistic PCA, and ICA. Recover mixed audio sources with ICA. Visualize latent spaces and compare reconstruction quality. Discuss when ICA outperforms PCA.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| PCA | Course 1, Chapter 06 — applied dimensionality reduction |
| EM algorithm | Course 2, Chapter 20 — learning probabilistic models |
| VAE latent spaces | Course 4, Chapter 03 — nonlinear factor models |

---

## Prerequisites

- [Chapter 12 — Applications](../chapter-12-applications/README.md)
- [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md)

---

## Self-Assessment

1. How does probabilistic PCA differ from standard PCA?
2. What assumption does ICA make that PCA does not?
3. When is factor analysis preferred over probabilistic PCA?
4. What is sparse coding and how does L1 promote sparsity?
5. How does the EM algorithm apply to factor analysis?
6. Why do linear factor models motivate autoencoders?

---

**Previous:** [Chapter 12 — Applications](../chapter-12-applications/README.md)
**Next:** [Chapter 14 — Autoencoders](../chapter-14-autoencoders/README.md)
