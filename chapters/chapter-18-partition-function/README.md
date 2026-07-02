# Chapter 18: The Partition Function

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 18
> **Part:** Part III: Deep Learning Research
> **Estimated time:** 11–13 hours
> **Prerequisites:** [Chapter 17 — Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md); [Chapter 16 — Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md)

---

## Chapter Overview

Undirected models require computing or approximating the partition function — often intractable in high dimensions. This chapter studies the challenge, contrastive divergence, noise-contrastive estimation (NCE), pseudolikelihood, and score matching. Understanding the partition function explains why many classical energy-based models were hard to train.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Define the partition function and explain why it is intractable for large models
2. Derive contrastive divergence and its k-step variants for RBM training
3. Explain noise-contrastive estimation as a classification-based approach
4. Apply pseudolikelihood and score matching as partition-free objectives
5. Compare exact, approximate, and bypass strategies for the partition function
6. Understand why NCE struggles in high dimensions
7. Connect partition function challenges to modern implicit generative models

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 18.1 | [The Partition Function Challenge](./section-01-the-partition-function-challenge.md) | Normalization constant; intractable sums/integrals |
| 18.2 | [Exact Methods](./section-02-exact-methods.md) | Small models; brute force; when tractable |
| 18.3 | [Contrastive Divergence](./section-03-contrastive-divergence.md) | K-step Gibbs; biased gradient; persistent CD |
| 18.4 | [Noise-Contrastive Estimation](./section-04-noise-contrastive-estimation.md) | Distinguish data from noise; logistic regression view |
| 18.5 | [Pseudolikelihood](./section-05-pseudolikelihood.md) | Conditional products; avoiding global normalization |
| 18.6 | [Score Matching](./section-06-score-matching.md) | Matching score functions; Hyvärinen objective |
| 18.7 | [Importance Sampling for Z](./section-07-importance-sampling-for-z.md) | Annealed importance sampling; bridge distributions |
| 18.8 | [Modern Implications](./section-08-modern-implications.md) | Implicit models; GANs bypass partition function |

**Start here:** [Section 18.1 — The Partition Function Challenge](./section-01-the-partition-function-challenge.md)

---

## Lab / Project

See also: [Lab 18](./section-lab-18-the-partition-function.md)

**Lab 18: Training an RBM**

Implement a small RBM trained with contrastive divergence. Visualize learned filters and generate samples via Gibbs sampling. Compare CD-1 vs CD-k training stability. Attempt NCE on the same model and discuss scalability limits.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Gibbs sampling | Course 3, Chapter 17 — MCMC foundation for CD |
| Energy-based models | Course 4, Chapter 07 — modern EBM training |
| GAN implicit density | Course 4, Chapter 04 — avoiding explicit partition functions |

---

## Prerequisites

- [Chapter 17 — Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md)
- [Chapter 16 — Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md)

---

## Self-Assessment

1. Why is the partition function intractable for large undirected models?
2. How does contrastive divergence approximate the log-likelihood gradient?
3. What is the key idea behind noise-contrastive estimation?
4. How does score matching avoid computing the partition function?
5. What is persistent contrastive divergence?
6. Why does NCE degrade in high-dimensional spaces?
7. How do GANs sidestep the partition function problem?

---

**Previous:** [Chapter 17 — Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md)
**Next:** [Chapter 19 — Approximate Inference](../chapter-19-approximate-inference/README.md)
