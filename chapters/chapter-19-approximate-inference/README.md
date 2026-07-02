# Chapter 19: Approximate Inference

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 19
> **Part:** Part III: Deep Learning Research
> **Estimated time:** 12–14 hours
> **Prerequisites:** [Chapter 18 — Partition Function](../chapter-18-partition-function/README.md); [Chapter 14 — Autoencoders](../chapter-14-autoencoders/README.md)

---

## Chapter Overview

Exact inference is rare in deep generative models — approximate methods are essential. This chapter covers variational inference, the EM algorithm, MAP inference, and variational autoencoders as the bridge between inference and deep learning. You will derive the ELBO and implement mean-field VI.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Distinguish inference problems: marginalization, MAP, and posterior approximation
2. Derive the evidence lower bound (ELBO) for variational inference
3. Implement mean-field variational inference for a simple model
4. Explain the EM algorithm as coordinate ascent on the ELBO
5. Formulate the variational autoencoder as amortized variational inference
6. Compare variational inference to MCMC in accuracy and scalability
7. Recognize reparameterization trick requirements for continuous latents

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 19.1 | [Inference in Deep Learning](./section-01-inference-in-deep-learning.md) | Posterior, marginal, MAP; intractability |
| 19.2 | [Variational Inference](./section-02-variational-inference.md) | ELBO derivation; KL minimization; Jensen's inequality |
| 19.3 | [Mean-Field Approximation](./section-03-mean-field-approximation.md) | Factorized posteriors; coordinate ascent updates |
| 19.4 | [EM Algorithm](./section-04-em-algorithm.md) | E-step as inference; M-step as learning; convergence |
| 19.5 | [MAP Inference](./section-05-map-inference.md) | Point estimates; sparsity; connection to regularization |
| 19.6 | [Variational Autoencoders](./section-06-variational-autoencoders.md) | Amortized inference; reparameterization trick; ELBO loss |
| 19.7 | [VI vs MCMC](./section-07-vi-vs-mcmc.md) | Bias-variance; scalability; when to use each |
| 19.8 | [Advanced VI Preview](./section-08-advanced-vi-preview.md) | Normalizing flows as flexible posteriors; IWAE |

**Start here:** [Section 19.1 — Inference in Deep Learning](./section-01-inference-in-deep-learning.md)

---

## Lab / Project

See also: [Lab 19](./section-lab-19-approximate-inference.md)

**Lab 19: Variational Autoencoder**

Implement a VAE on MNIST from scratch: encoder, reparameterization, decoder, ELBO loss with reconstruction + KL terms. Visualize the latent space and interpolate between digits. Compare reconstruction quality to a deterministic autoencoder from Chapter 14.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| EM for probabilistic models | Course 2, Chapter 20 — learning probabilistic models |
| VAE deep dive | Course 4, Chapter 03 — full VAE implementation and applications |
| Diffusion as hierarchical VI | Course 4, Chapter 08 — modern approximate inference |

---

## Prerequisites

- [Chapter 18 — Partition Function](../chapter-18-partition-function/README.md)
- [Chapter 14 — Autoencoders](../chapter-14-autoencoders/README.md)

---

## Self-Assessment

1. Derive the ELBO and explain each term.
2. What does mean-field approximation assume about the posterior?
3. How does the EM algorithm relate to variational inference?
4. What is the reparameterization trick and why is it needed?
5. How does a VAE differ from a standard autoencoder?
6. When is variational inference preferred over MCMC?
7. What is amortized inference?

---

**Previous:** [Chapter 18 — The Partition Function](../chapter-18-partition-function/README.md)
**Next:** [Chapter 20 — Deep Generative Models](../chapter-20-deep-generative-models/README.md)
