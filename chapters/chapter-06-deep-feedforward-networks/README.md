# Chapter 06: Deep Feedforward Networks

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 6
> **Part:** Part II: Deep Networks — Modern Practice
> **Estimated time:** 14–15 hours
> **Prerequisites:** [Chapter 05 — Machine Learning Basics](../chapter-05-machine-learning-basics/README.md); [Course 1 — Chapter 09: Neural Networks](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-09-neural-networks/README.md)

---

## Chapter Overview

The core of deep learning: stacked nonlinear transformations learned by gradient descent. Starting from the XOR problem that shattered early perceptrons, you will derive backpropagation, analyze hidden unit architectures (ReLU, sigmoid, tanh, softmax), understand universal approximation, and implement a fully connected network from scratch.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why depth enables representation of complex functions
2. Derive the backpropagation algorithm for arbitrary computational graphs
3. Compare activation functions and their gradient flow properties
4. Implement forward and backward passes for a multilayer perceptron
5. Analyze the XOR problem and how hidden layers solve non-linear separability
6. Understand softmax output layers for multi-class classification
7. Recognize architectural design choices: depth vs width, parameter count
8. Connect feedforward networks to the chain rule from calculus

---

## Sections

| # | Section | Status | Topics |
|---|--------|--------|--------|
| 6.1 | [Learning XOR](./section-01-learning-xor.md) | ✅ | Perceptron limits; hidden layers; feature composition |
| 6.2 | [Gradient-Based Learning](./section-02-gradient-based-learning.md) | ✅ | Computational graphs; chain rule; symbolic vs automatic diff |
| 6.3 | [Hidden Units](./section-03-hidden-units.md) | ✅ | ReLU, leaky ReLU, sigmoid, tanh, maxout; dying ReLU |
| 6.4 | [Architecture Design](./section-04-architecture-design.md) | ✅ | Depth vs width; layer sizing; output layer matching |
| 6.5 | [Backpropagation Derivation](./section-05-backpropagation-derivation.md) | ✅ | Vector-Jacobian products; layer-wise gradients |
| 6.6 | [Universal Approximation](./section-06-universal-approximation.md) | ✅ | Depth efficiency; when shallow nets suffice |
| 6.7 | [Softmax and Multinomial Outputs](./section-07-softmax-and-multinomial-outputs.md) | ✅ | Multiclass classification; log-softmax pairing |
| 6.8 | [Implementation from Scratch](./section-08-implementation-from-scratch.md) | ✅ | NumPy MLP; modular Layer classes; training loop |
| 6.9 | [PyTorch Autograd Comparison](./section-09-pytorch-autograd-comparison.md) | ✅ | nn.Chapter; loss.backward(); equivalence check |

---

## Lab / Project

See also: [Lab 06](./section-lab-06-deep-feedforward-networks.md)

**Lab 06: MLP from Scratch**

Implement a fully connected network in NumPy that solves XOR and classifies MNIST digits (≥95% test accuracy). Derive and unit-test gradients for affine and ReLU layers. Match PyTorch autograd gradients on identical inputs. Visualize hidden layer activations for misclassified digits.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Keras Dense layers | Course 1, Chapter 09 — practical neural networks first |
| Neural network theory | Course 2, Chapter 21 — AIMA deep learning chapter |
| MLP building blocks | Course 4, Chapter 02 — generative model foundations |

---

## Prerequisites

- [Chapter 05 — Machine Learning Basics](../chapter-05-machine-learning-basics/README.md)
- [Course 1 — Chapter 09: Neural Networks](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-09-neural-networks/README.md)

---

## Self-Assessment

1. Why cannot a single-layer perceptron solve XOR?
2. Derive the gradient of ReLU and explain the dying ReLU problem.
3. What is the chain rule's role in backpropagation?
4. When would you use tanh instead of ReLU?
5. How does softmax relate to multinomial logistic regression?
6. What does universal approximation guarantee (and not guarantee)?
7. How do you verify backpropagation correctness?

---

**Previous:** [Chapter 05 — Machine Learning Basics](../chapter-05-machine-learning-basics/README.md)
**Next:** [Chapter 07 — Regularization for Deep Learning](../chapter-07-regularization/README.md)
