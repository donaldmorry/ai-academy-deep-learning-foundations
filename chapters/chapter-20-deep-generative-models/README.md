# Chapter 20: Deep Generative Models

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 20
> **Part:** Part III: Deep Learning Research
> **Estimated time:** 12–14 hours
> **Prerequisites:** [Chapter 19 — Approximate Inference](../chapter-19-approximate-inference/README.md); [Chapter 18 — Partition Function](../chapter-18-partition-function/README.md)

---

## Chapter Overview

The capstone of Goodfellow et al.: deep generative models that learn to produce data. This chapter covers restricted Boltzmann machines, deep belief networks, directed generative nets (sigmoid belief nets, NADE), and evaluation of generative models. You will understand the historical arc from RBMs to modern GANs, VAEs, and diffusion models in Course 4.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Describe RBM energy function, bipartite structure, and contrastive training
2. Explain deep belief networks and layer-wise pretraining
3. Understand directed generative models and ancestral sampling
4. Compare tractable vs intractable likelihood models
5. Evaluate generative models: log-likelihood, Parzen windows, sample quality
6. Recognize how GANs, VAEs, and flows extend the frameworks in this chapter
7. Synthesize Part III into a coherent generative modeling roadmap

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 20.1 | [Restricted Boltzmann Machines](./section-01-restricted-boltzmann-machines.md) | Energy function; visible/hidden units; bipartite graph |
| 20.2 | [Training RBMs](./section-02-training-rbms.md) | Contrastive divergence; persistent CD; weight updates |
| 20.3 | [Deep Belief Networks](./section-03-deep-belief-networks.md) | Stacking RBMs; greedy layer-wise pretraining; fine-tuning |
| 20.4 | [Directed Generative Models](./section-04-directed-generative-models.md) | Sigmoid belief nets; ancestral sampling; likelihood |
| 20.5 | [NADE and Autoregressive Models](./section-05-nade-and-autoregressive-models.md) | Ordered generation; tractable likelihood |
| 20.6 | [Evaluating Generative Models](./section-06-evaluating-generative-models.md) | Log-likelihood, IS, FID preview; sample quality vs density |
| 20.7 | [From RBMs to Modern Generative AI](./section-07-from-rbms-to-modern-generative-ai.md) | GANs, VAEs, flows, diffusion — Course 4 roadmap |
| 20.8 | [Part III Synthesis](./section-08-part-iii-synthesis.md) | Research themes; open problems; capstone preparation |

**Start here:** [Section 20.1 — Restricted Boltzmann Machines](./section-01-restricted-boltzmann-machines.md)

---

## Lab / Project

See also: [Lab 20](./section-lab-20-deep-generative-models.md)

**Lab 20: Generative Model Capstone**

Train an RBM or deep belief network on MNIST and generate samples. Implement a simple autoregressive model (NADE-style) for comparison. Evaluate both with log-likelihood estimates and visual sample quality. Write a 2-page roadmap connecting this work to three Course 4 chapters (VAE, GAN, Diffusion) you plan to study next.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Generative vs discriminative | Course 4, Chapter 01 — taxonomy and probability foundations |
| GANs and advanced generative models | Course 4, Chapters 04, 08, 10 — modern generative AI |
| Deep learning research context | Course 2, Chapter 28 — future of AI and open problems |

---

## Prerequisites

- [Chapter 19 — Approximate Inference](../chapter-19-approximate-inference/README.md)
- [Chapter 18 — Partition Function](../chapter-18-partition-function/README.md)

---

## Self-Assessment

1. What makes an RBM restricted compared to a general Boltzmann machine?
2. How are deep belief networks trained layer by layer?
3. What is the difference between directed and undirected generative models?
4. Why is evaluating generative models difficult?
5. How does NADE achieve tractable likelihood?
6. What three modern generative approaches extend this chapter's ideas?
7. How does Part III prepare you for Course 4?

---

**Previous:** [Chapter 19 — Approximate Inference](../chapter-19-approximate-inference/README.md)
