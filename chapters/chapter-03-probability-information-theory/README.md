# Chapter 03: Probability and Information Theory

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 3
> **Part:** Part I: Applied Math and Machine Learning Basics
> **Estimated time:** 12–14 hours
> **Prerequisites:** [Chapter 02 — Linear Algebra](../chapter-02-linear-algebra/README.md); [Course 2 — Chapter 12: Quantifying Uncertainty](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-12-quantifying-uncertainty/README.md)

---

## Chapter Overview

Deep learning is probabilistic at its core: loss functions encode likelihoods, dropout approximates Bayesian inference, and generative models define joint distributions. This chapter builds random variables, common distributions, Bayes' rule, expectation, information theory (entropy, KL divergence, cross-entropy), and maximum likelihood — the statistical backbone of everything that follows.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Manipulate discrete and continuous random variables and their distributions
2. Apply Bayes' rule to invert conditional probabilities in learning problems
3. Compute expectation, variance, and covariance of multivariate distributions
4. Derive and interpret entropy, cross-entropy, and KL divergence
5. Formulate learning as maximum likelihood and maximum a posteriori estimation
6. Connect common loss functions (MSE, cross-entropy) to probabilistic models
7. Use information-theoretic quantities to reason about representation quality

---

## Sections

| # | Section | Status | Topics |
|---|--------|--------|--------|
| 3.1 | [Why Probability?](./section-01-why-probability.md) | ✅ | Uncertainty in ML; frequentist vs Bayesian views |
| 3.2 | [Random Variables](./section-02-random-variables.md) | ✅ | Discrete vs continuous; PMF, PDF, CDF |
| 3.3 | [Common Distributions](./section-03-common-distributions.md) | ✅ | Bernoulli, Gaussian, multinomial, Laplace, mixtures |
| 3.4 | [Bayes' Rule](./section-04-bayes-rule.md) | ✅ | Prior, likelihood, posterior; medical test intuition |
| 3.5 | [Expectation and Variance](./section-05-expectation-and-variance.md) | ✅ | Linearity; variance of sums; covariance matrices |
| 3.6 | [Information Theory](./section-06-information-theory.md) | ✅ | Entropy; differential entropy; mutual information |
| 3.7 | [KL Divergence and Cross-Entropy](./section-07-kl-divergence-and-cross-entropy.md) | ✅ | Asymmetry; coding interpretation; loss functions |
| 3.8 | [Structured Probabilistic Models](./section-08-structured-probabilistic-models.md) | ✅ | Graphical model preview; factorization |
| 3.9 | [Maximum Likelihood](./section-09-maximum-likelihood.md) | ✅ | MLE; log-likelihood; connection to empirical risk |

---

## Lab / Project

See also: [Lab 03](./section-lab-03-probability-and-information-theory.md)

**Lab 03: From Distributions to Loss Functions**

Fit a Gaussian to 1-D data via MLE. Derive and implement binary cross-entropy from Bernoulli MLE. Compute KL divergence between two Gaussians analytically and numerically. Show that minimizing cross-entropy equals minimizing KL to the empirical distribution.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Naive Bayes classifiers | Course 1, Chapter 03 — classification with probability |
| Bayesian networks and HMMs | Course 2, Chapters 12–14 — formal probabilistic reasoning |
| VAE ELBO objective | Course 4, Chapter 03 — KL term in variational inference |

---

## Prerequisites

- [Chapter 02 — Linear Algebra](../chapter-02-linear-algebra/README.md)
- [Course 2 — Chapter 12: Quantifying Uncertainty](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-12-quantifying-uncertainty/README.md)

---

## Self-Assessment

1. Derive cross-entropy loss for binary classification from Bernoulli MLE.
2. Why is KL divergence asymmetric?
3. What does high entropy indicate about a distribution?
4. How does Bayes' rule connect priors and posteriors in learning?
5. When is MAP estimation preferred over MLE?
6. What is the relationship between mutual information and independence?
7. How does the Gaussian PDF relate to MSE loss?

---

**Previous:** [Chapter 02 — Linear Algebra for Machine Learning](../chapter-02-linear-algebra/README.md)
**Next:** [Chapter 04 — Numerical Computation](../chapter-04-numerical-computation/README.md)
