# Chapter 14: Autoencoders

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 14
> **Part:** Part III: Deep Learning Research
> **Estimated time:** 11–13 hours
> **Prerequisites:** [Chapter 13 — Linear Factor Models](../chapter-13-linear-factor-models/README.md); [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)

---

## Chapter Overview

Autoencoders learn compressed representations by reconstructing inputs through a bottleneck. This chapter covers undercomplete autoencoders, regularized variants (denoising, contractive, sparse), and their use for dimensionality reduction, denoising, and pretraining. You will connect shallow autoencoders to PCA and deep autoencoders to nonlinear manifold learning.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Define encoder-decoder architecture and reconstruction loss
2. Explain how undercomplete autoencoders perform nonlinear dimensionality reduction
3. Implement denoising autoencoders and interpret as manifold learning
4. Apply contractive and sparse regularization to learned representations
5. Connect linear autoencoders to PCA via SVD
6. Use autoencoders for anomaly detection via reconstruction error
7. Prepare for VAEs by understanding encoder limitations

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 14.1 | [Undercomplete Autoencoders](./section-01-undercomplete-autoencoders.md) | Bottleneck; compression; nonlinear PCA |
| 14.2 | [Regularized Autoencoders](./section-02-regularized-autoencoders.md) | Capacity control; overcomplete networks |
| 14.3 | [Denoising Autoencoders](./section-03-denoising-autoencoders.md) | Corruption process; score matching connection |
| 14.4 | [Contractive Autoencoders](./section-04-contractive-autoencoders.md) | Jacobian penalty; local invariance |
| 14.5 | [Sparse Autoencoders](./section-05-sparse-autoencoders.md) | KL sparsity penalty; overcomplete representations |
| 14.6 | [Autoencoder Applications](./section-06-autoencoder-applications.md) | Dimensionality reduction; pretraining; anomaly detection |
| 14.7 | [From Autoencoders to VAEs](./section-07-from-autoencoders-to-vaes.md) | Probabilistic encoder; limitations of deterministic codes |
| 14.8 | [Implementation](./section-08-implementation.md) | PyTorch autoencoder; convolutional autoencoders for images |

**Start here:** [Section 14.1 — Undercomplete Autoencoders](./section-01-undercomplete-autoencoders.md)

---

## Lab / Project

See also: [Lab 14](./section-lab-14-autoencoders.md)

**Lab 14: Denoising Convolutional Autoencoder**

Train a convolutional autoencoder on MNIST with Gaussian noise corruption. Visualize reconstructions and 2-D latent space (via bottleneck or t-SNE). Use reconstruction error for anomaly detection on out-of-distribution digits. Compare undercomplete vs overcomplete with sparsity penalty.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Anomaly detection intuition | Course 1, Chapter 03 — classification baselines for fraud |
| Unsupervised representation | Course 2, Chapter 19 — learning without labels |
| VAE architecture | Course 4, Chapter 03 — probabilistic autoencoders |

---

## Prerequisites

- [Chapter 13 — Linear Factor Models](../chapter-13-linear-factor-models/README.md)
- [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)

---

## Self-Assessment

1. How does an undercomplete autoencoder prevent copying the input?
2. What does a denoising autoencoder learn about the data manifold?
3. How is a linear autoencoder related to PCA?
4. When would you use reconstruction error for anomaly detection?
5. What limitation of deterministic autoencoders do VAEs address?
6. How does the contractive penalty encourage useful features?
7. What is the tradeoff between bottleneck size and reconstruction quality?

---

**Previous:** [Chapter 13 — Linear Factor Models](../chapter-13-linear-factor-models/README.md)
**Next:** [Chapter 15 — Representation Learning](../chapter-15-representation-learning/README.md)
