# Chapter 04: Numerical Computation

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 4
> **Part:** Part I: Applied Math and Machine Learning Basics
> **Estimated time:** 10–12 hours
> **Prerequisites:** [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md); [Chapter 02 — Linear Algebra](../chapter-02-linear-algebra/README.md)

---

## Chapter Overview

Neural networks amplify numerical errors — a poorly conditioned Hessian or unstable softmax can silently destroy training. This chapter covers overflow/underflow, conditioning, gradient-based optimization foundations, and constrained optimization. You will learn practical tricks (log-sum-exp, gradient clipping) that separate working implementations from fragile ones.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Identify overflow and underflow failure modes in exponentials and softmax
2. Apply the log-sum-exp trick for numerically stable log-partition functions
3. Assess ill-conditioning via eigenvalue spectra of matrices
4. Understand first-order and second-order optimization at a computational level
5. Formulate constrained optimization with Lagrange multipliers and KKT conditions
6. Recognize when finite-precision arithmetic limits gradient accuracy
7. Implement numerically stable softmax and log-softmax in NumPy

---

## Sections

| # | Section | Status | Topics |
|---|--------|--------|--------|
| 4.1 | [Overflow and Underflow](./section-01-overflow-and-underflow.md) | ✅ | Floating-point limits; catastrophic cancellation |
| 4.2 | [Ill-Conditioning](./section-02-ill-conditioning.md) | ✅ | Condition number; sensitivity; Hessian eigenvalues |
| 4.3 | [Gradient-Based Optimization](./section-03-gradient-based-optimization.md) | ✅ | Critical points; local minima; saddle points |
| 4.4 | [Constrained Optimization](./section-04-constrained-optimization.md) | ✅ | Lagrange multipliers; KKT; projection methods |
| 4.5 | [Numerically Stable Softmax](./section-05-numerically-stable-softmax.md) | ✅ | Log-sum-exp; log-softmax; cross-entropy pairing |
| 4.6 | [Jacobian and Hessian Computation](./section-06-jacobian-and-hessian-computation.md) | ✅ | Computational cost; automatic differentiation preview |
| 4.7 | [Debugging Numerical Issues](./section-07-debugging-numerical-issues.md) | ✅ | NaN detection; gradient checks; scale monitoring |
| 4.8 | [Linear Least Squares](./section-08-linear-least-squares.md) | ✅ | OLS objective; normal equations; gradient descent; pseudoinverse |

---

## Lab / Project

See also: [Lab 04](./section-lab-04-numerical-computation.md)

**Lab 04: Numerical Stability Challenge**

Demonstrate softmax overflow on large logits and fix with log-sum-exp. Compare naive vs stable cross-entropy on extreme inputs. Plot loss landscape conditioning for a 2-D quadratic and a Rosenbrock function. Implement gradient checking for a small neural network layer.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Gradient descent in practice | Course 1, Chapter 09 — Keras training without theory |
| Optimization in search | Course 2, Chapter 04 — local search and continuous spaces |
| Flow model Jacobians | Course 4, Chapter 06 — log-determinant numerical stability |

---

## Prerequisites

- [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md)
- [Chapter 02 — Linear Algebra](../chapter-02-linear-algebra/README.md)

---

## Self-Assessment

1. Why does computing softmax directly fail for large positive logits?
2. What does a high condition number imply for optimization?
3. State the log-sum-exp trick and why it works.
4. What is the difference between a local minimum and a saddle point?
5. When are Lagrange multipliers used in deep learning?
6. How do you detect silent NaN propagation during training?

---

**Previous:** [Chapter 03 — Probability and Information Theory](../chapter-03-probability-information-theory/README.md)
**Next:** [Chapter 05 — Machine Learning Basics](../chapter-05-machine-learning-basics/README.md)
