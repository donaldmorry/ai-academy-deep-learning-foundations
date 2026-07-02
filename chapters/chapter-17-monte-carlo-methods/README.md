# Chapter 17: Monte Carlo Methods

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 17
> **Part:** Part III: Deep Learning Research
> **Estimated time:** 11–13 hours
> **Prerequisites:** [Chapter 16 — Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md); [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md)

---

## Chapter Overview

Many integrals in probabilistic deep learning are intractable — Monte Carlo methods provide the toolkit to approximate them. This chapter covers sampling, importance sampling, Markov chain Monte Carlo (Metropolis-Hastings, Gibbs), and their role in training and evaluating generative models.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Estimate expectations via Monte Carlo sampling and assess variance
2. Apply importance sampling and understand weight degeneracy
3. Implement Metropolis-Hastings and Gibbs sampling for simple distributions
4. Diagnose MCMC convergence with burn-in and autocorrelation
5. Connect Monte Carlo to contrastive divergence in RBMs
6. Recognize when MCMC is too slow for high-dimensional deep learning
7. Use sampling for Bayesian neural network approximation preview

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 17.1 | [Sampling and Monte Carlo](./section-01-sampling-and-monte-carlo.md) | Law of large numbers; Monte Carlo integration |
| 17.2 | [Importance Sampling](./section-02-importance-sampling.md) | Proposal distributions; weight normalization; variance reduction |
| 17.3 | [Markov Chain Monte Carlo](./section-03-markov-chain-monte-carlo.md) | Detailed balance; ergodicity; stationary distribution |
| 17.4 | [Metropolis-Hastings](./section-04-metropolis-hastings.md) | Acceptance ratio; random walk proposals; tuning |
| 17.5 | [Gibbs Sampling](./section-05-gibbs-sampling.md) | Full conditional sampling; block Gibbs; data augmentation |
| 17.6 | [Convergence Diagnostics](./section-06-convergence-diagnostics.md) | Burn-in; autocorrelation; effective sample size |
| 17.7 | [MCMC in Deep Learning](./section-07-mcmc-in-deep-learning.md) | Contrastive divergence; persistent CD; limitations at scale |
| 17.8 | [Ancestral vs MCMC Sampling](./section-08-ancestral-vs-mcmc-sampling.md) | When each applies in generative models |

**Start here:** [Section 17.1 — Sampling and Monte Carlo](./section-01-sampling-and-monte-carlo.md)

---

## Lab / Project

See also: [Lab 17](./section-lab-17-monte-carlo-methods.md)

**Lab 17: MCMC Sampling**

Sample from a 2-D multimodal distribution using Metropolis-Hastings and Gibbs sampling. Compare to importance sampling. Estimate the partition function of a small RBM via annealed importance sampling (simplified). Plot trace plots and autocorrelation to assess convergence.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Probability sampling | Course 2, Chapter 12 — basic Monte Carlo in AI |
| Contrastive divergence | Course 3, Chapter 18 — partition function estimation |
| Langevin dynamics in EBM training | Course 4, Chapter 07 — sampling for generation |

---

## Prerequisites

- [Chapter 16 — Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md)
- [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md)

---

## Self-Assessment

1. What does the law of large numbers guarantee for Monte Carlo estimates?
2. When does importance sampling fail (weight degeneracy)?
3. State the Metropolis-Hastings acceptance criterion.
4. What is burn-in and why is it needed?
5. How does Gibbs sampling differ from Metropolis-Hastings?
6. Why is naive MCMC impractical for training large deep generative models?
7. How does contrastive divergence use MCMC approximations?

---

**Previous:** [Chapter 16 — Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md)
**Next:** [Chapter 18 — The Partition Function](../chapter-18-partition-function/README.md)
