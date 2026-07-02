# Chapter 05: Machine Learning Basics

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 5
> **Part:** Part I: Applied Math and Machine Learning Basics
> **Estimated time:** 12–14 hours
> **Prerequisites:** [Chapter 04 — Numerical Computation](../chapter-04-numerical-computation/README.md); [Course 1 — Chapter 03: Classification Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-03-classification-models/README.md)

---

## Chapter Overview

Bridge classical machine learning theory to deep learning. This chapter formalizes capacity, overfitting, underfitting, bias-variance tradeoff, regularization, hyperparameters, maximum likelihood, Bayesian inference, and stochastic gradient descent. You will understand *why* deep networks generalize (and when they don't) before building them in Part II.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Define capacity, underfitting, and overfitting in terms of training vs test error
2. Analyze the bias-variance decomposition for squared loss
3. Distinguish parameters, hyperparameters, and model selection criteria
4. Formulate supervised learning as empirical risk minimization
5. Derive the gradient of common losses and connect to SGD updates
6. Explain Bayesian inference and how priors act as regularizers
7. Describe the role of validation sets and early stopping
8. Compare batch, mini-batch, and online gradient descent

---

## Sections

| # | Section | Status | Topics |
|---|--------|--------|--------|
| 5.1 | [Learning Algorithms](./section-01-learning-algorithms.md) | ✅ | Training set, test set, generalization error |
| 5.2 | [Capacity and Overfitting](./section-02-capacity-and-overfitting.md) | ✅ | VC dimension intuition; U-shaped risk curves |
| 5.3 | [Estimation, Bias, and Variance](./section-03-estimation-bias-and-variance.md) | ✅ | Bias-variance tradeoff; model complexity |
| 5.4 | [Regularization](./section-04-regularization.md) | ✅ | Explicit vs implicit; weight decay; data augmentation preview |
| 5.5 | [Hyperparameters and Validation](./section-05-hyperparameters-and-validation.md) | ✅ | Grid search; cross-validation; test set hygiene |
| 5.6 | [Maximum Likelihood Estimation](./section-06-maximum-likelihood-estimation.md) | ✅ | Consistency; asymptotic efficiency |
| 5.7 | [Bayesian Statistics](./section-07-bayesian-statistics.md) | ✅ | Posterior; MAP; full predictive distribution |
| 5.8 | [Supervised Learning Algorithms](./section-08-supervised-learning-algorithms.md) | ✅ | Linear regression; logistic regression review |
| 5.9 | [Stochastic Gradient Descent](./section-09-stochastic-gradient-descent.md) | ✅ | Mini-batches; noise as regularization; convergence |
| 5.10 | [Building Machine Learning Algorithms](./section-10-building-machine-learning-algorithms.md) | ✅ | Design patterns; feature pipelines vs end-to-end |

---

## Lab / Project

See also: [Lab 05](./section-lab-05-machine-learning-basics.md)

**Lab 05: Bias-Variance and SGD**

On a polynomial regression task, plot train/test error vs model degree to demonstrate overfitting. Implement SGD for logistic regression from scratch and compare convergence to batch gradient descent. Add L2 regularization and show the effect on weight norms and generalization.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Train/validation splits | Course 1, Chapter 07 — operationalizing models |
| Learning from examples | Course 2, Chapter 19 — decision trees and linear models |
| Discriminative vs generative | Course 4, Chapter 01 — modeling framework choice |

---

## Prerequisites

- [Chapter 04 — Numerical Computation](../chapter-04-numerical-computation/README.md)
- [Course 1 — Chapter 03: Classification Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-03-classification-models/README.md)

---

## Self-Assessment

1. What is the bias-variance tradeoff in your own words?
2. How does L2 regularization relate to a Gaussian prior in MAP estimation?
3. Why use mini-batches instead of full-batch or single-example SGD?
4. What is wrong with tuning hyperparameters on the test set?
5. When does increasing model capacity reduce bias but increase variance?
6. How is MLE connected to minimizing cross-entropy?
7. What role does SGD noise play in escaping sharp minima?

---

**Previous:** [Chapter 04 — Numerical Computation](../chapter-04-numerical-computation/README.md)
**Next:** [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)
