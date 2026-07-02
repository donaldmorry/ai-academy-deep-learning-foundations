# Chapter 16: Structured Probabilistic Models

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 16
> **Part:** Part III: Deep Learning Research
> **Estimated time:** 12–14 hours
> **Prerequisites:** [Chapter 15 — Representation Learning](../chapter-15-representation-learning/README.md); [Course 2 — Chapter 13: Probabilistic Reasoning](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md)

---

## Chapter Overview

Structured probabilistic models represent dependencies among variables via graphs. This chapter covers graphical models (Bayesian networks, MRFs), sampling, and inference — the foundation for deep generative models. You will factorize joint distributions, understand conditional independence, and connect classical PGMs to modern deep architectures.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Represent joint distributions using directed and undirected graphical models
2. Apply conditional independence d-separation and Markov blankets
3. Implement ancestral and Gibbs sampling for simple models
4. Understand inference as computing or approximating marginals and MAP
5. Connect RBM and deep belief network structure to graphical models
6. Compare tractable vs intractable inference scenarios
7. Relate structured models to neural network factorizations

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 16.1 | [Graphical Model Notation](./section-01-graphical-model-notation.md) | Nodes, edges, factorization; plate notation |
| 16.2 | [Bayesian Networks](./section-02-bayesian-networks.md) | Directed acyclic graphs; causal interpretation |
| 16.3 | [Undirected Models](./section-03-undirected-models.md) | MRFs; cliques; energy functions |
| 16.4 | [Conditional Independence](./section-04-conditional-independence.md) | d-separation; Markov blankets; I-maps |
| 16.5 | [Inference Overview](./section-05-inference-overview.md) | Exact vs approximate; complexity classes |
| 16.6 | [Sampling Methods Preview](./section-06-sampling-methods-preview.md) | Ancestral sampling; Gibbs; MCMC motivation |
| 16.7 | [Deep Learning as Graphical Models](./section-07-deep-learning-as-graphical-models.md) | RBM factorization; DBN structure |
| 16.8 | [Structured Models in Practice](./section-08-structured-models-in-practice.md) | HMMs, CRFs, neural CRF preview |

**Start here:** [Section 16.1 — Graphical Model Notation](./section-01-graphical-model-notation.md)

---

## Lab / Project

See also: [Lab 16](./section-lab-16-structured-probabilistic-models.md)

**Lab 16: Graphical Model Inference**

Define a small Bayesian network (≥5 nodes) for a domain of your choice. Implement ancestral sampling and exact inference for a polytree. Compare Gibbs sampling estimates to exact marginals. Draw the corresponding factor graph for an RBM.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Bayesian networks | Course 2, Chapter 13 — probabilistic reasoning |
| HMMs and temporal models | Course 2, Chapter 14 — reasoning over time |
| Energy-based models | Course 4, Chapter 07 — undirected generative models |

---

## Prerequisites

- [Chapter 15 — Representation Learning](../chapter-15-representation-learning/README.md)
- [Course 2 — Chapter 13: Probabilistic Reasoning](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md)

---

## Self-Assessment

1. How does a Bayesian network factorize a joint distribution?
2. What is d-separation and when is it used?
3. What is the difference between directed and undirected models?
4. When is exact inference tractable in graphical models?
5. How is an RBM represented as an undirected graphical model?
6. What is a Markov blanket?
7. Why do deep models often require approximate inference?

---

**Previous:** [Chapter 15 — Representation Learning](../chapter-15-representation-learning/README.md)
**Next:** [Chapter 17 — Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md)
