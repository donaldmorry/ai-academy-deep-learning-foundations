# Deep Learning - Mathematical Foundations and Research Practice

<p align="center">
  <img src="./assets/course-symbol.png" alt="Symbolic banner for deep learning mathematics, optimization, and neural network theory" width="100%">
</p>

A rigorous deep learning course built around the mathematical and conceptual arc of Goodfellow, Bengio, and Courville's *Deep Learning*. This repository is for learners who want to understand neural networks below the API layer: linear algebra, probability, numerical computation, optimization, regularization, convolutional networks, sequence models, representation learning, inference, and generative models.

The course is intentionally more mathematical than Course 1. It is written to help you move from building models to reasoning about why they train, why they fail, and how the major families of deep models connect.

## Who This Course Is For

- Engineers who can train models but want deeper theory.
- Students preparing for graduate-level machine learning or AI research.
- Practitioners who need to debug optimization, generalization, and representation failures.
- Learners moving toward generative modeling, deep RL, or modern LLM systems.

You should know Python, basic ML workflows, and high-school algebra. The early chapters build the necessary linear algebra, probability, and numerical foundations.

## What You Will Be Able To Do

By the end of the course, you will be able to:

1. Use tensors, matrix factorizations, probability, entropy, and KL divergence fluently.
2. Diagnose numerical instability, conditioning, overflow, underflow, and gradient pathologies.
3. Explain capacity, bias, variance, maximum likelihood, Bayesian estimation, and SGD.
4. Derive and implement core ideas behind feedforward networks and backpropagation.
5. Compare regularization and optimization strategies for deep networks.
6. Reason about CNNs, sequence models, practical methodology, and large-scale applications.
7. Understand autoencoders, representation learning, graphical models, MCMC, variational inference, and deep generative models.
8. Read modern deep learning papers with enough background to follow the assumptions.

## Curriculum Map

| Chapter | Focus | Sections |
|---------|-------|----------|
| [01](./chapters/chapter-01-introduction/README.md) | Introduction to Deep Learning | 7 |
| [02](./chapters/chapter-02-linear-algebra/README.md) | Linear Algebra for Machine Learning | 9 |
| [03](./chapters/chapter-03-probability-information-theory/README.md) | Probability and Information Theory | 10 |
| [04](./chapters/chapter-04-numerical-computation/README.md) | Numerical Computation | 9 |
| [05](./chapters/chapter-05-machine-learning-basics/README.md) | Machine Learning Basics | 11 |
| [06](./chapters/chapter-06-deep-feedforward-networks/README.md) | Deep Feedforward Networks | 10 |
| [07](./chapters/chapter-07-regularization/README.md) | Regularization for Deep Learning | 8 |
| [08](./chapters/chapter-08-optimization/README.md) | Optimization for Training Deep Models | 10 |
| [09](./chapters/chapter-09-convolutional-networks/README.md) | Convolutional Networks | 10 |
| [10](./chapters/chapter-10-sequence-modeling/README.md) | Sequence Modeling: Recurrent and Recursive Nets | 10 |
| [11](./chapters/chapter-11-practical-methodology/README.md) | Practical Methodology | 9 |
| [12](./chapters/chapter-12-applications/README.md) | Applications | 8 |
| [13](./chapters/chapter-13-linear-factor-models/README.md) | Linear Factor Models | 8 |
| [14](./chapters/chapter-14-autoencoders/README.md) | Autoencoders | 9 |
| [15](./chapters/chapter-15-representation-learning/README.md) | Representation Learning | 9 |
| [16](./chapters/chapter-16-structured-probabilistic-models/README.md) | Structured Probabilistic Models | 9 |
| [17](./chapters/chapter-17-monte-carlo-methods/README.md) | Monte Carlo Methods | 9 |
| [18](./chapters/chapter-18-partition-function/README.md) | The Partition Function | 9 |
| [19](./chapters/chapter-19-approximate-inference/README.md) | Approximate Inference | 9 |
| [20](./chapters/chapter-20-deep-generative-models/README.md) | Deep Generative Models | 9 |

## How To Study

Do not rush the foundations. For the first five chapters, work examples by hand before coding. For the network chapters, implement small pieces before using high-level frameworks. For the research chapters, focus on what distribution is being modeled, what approximation is being made, and what objective is being optimized.

Recommended rhythm:

- Read one section slowly.
- Reproduce one equation or derivation from memory.
- Run or sketch the smallest implementation.
- Write one diagnostic question: what would reveal that this idea is failing?

## Capstone

The capstone asks you to analyze, implement, and critique a deep learning method with mathematical depth. It should include a model description, objective, training procedure, diagnostic plots, ablations, and failure analysis. See [the capstone specification](./projects/capstone/README.md).

## Repository Guide

| Path | Purpose |
|------|---------|
| `chapters/` | Course chapters and section files |
| `projects/` | Capstone project specification and rubrics |
| `resources/` | Supplementary references and study aids |
| `assets/` | Repository banner and visual assets |
| `GLOSSARY.md` | Shared technical vocabulary |
| `MATH_CONVENTIONS.md` | Math formatting conventions |
| `ASSESSMENT_APPENDIX.md` | Reusable mastery prompts and review templates |

## Source And Attribution

This is an independent educational curriculum inspired by Ian Goodfellow, Yoshua Bengio, and Aaron Courville's *Deep Learning*. It is not a replacement for the book. Use the original text as the primary reference and this repository as a structured companion for study, implementation, and review.

## Start Here

Begin with [Chapter 01: Introduction to Deep Learning](./chapters/chapter-01-introduction/README.md).
