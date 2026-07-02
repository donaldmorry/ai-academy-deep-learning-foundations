# Chapter 09: Convolutional Networks

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 9
> **Part:** Part II: Deep Networks — Modern Practice
> **Estimated time:** 12–14 hours
> **Prerequisites:** [Chapter 08 — Optimization](../chapter-08-optimization/README.md); [Course 1 — Chapter 10: CNNs](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md)

---

## Chapter Overview

Convolutional neural networks exploit spatial structure in images through local connectivity, parameter sharing, and equivariance. This chapter covers convolution operations, pooling, classical architectures (LeNet, AlexNet, VGG, ResNet concepts), and modern variants. You will understand why CNNs dominate computer vision and how to design effective architectures.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Explain convolution, cross-correlation, and their implementation as matrix operations
2. Analyze parameter efficiency from local receptive fields and weight sharing
3. Implement Conv2D, pooling, and batch norm layers from scratch or via frameworks
4. Describe canonical CNN architectures and their design principles
5. Apply transfer learning with pretrained convolutional backbones
6. Understand equivariance and invariance properties of conv and pool layers
7. Recognize extensions: 1-D conv for sequences, dilated conv, depthwise separable conv

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 9.1 | [The Convolution Operation](./section-01-the-convolution-operation.md) | Cross-correlation; kernels; stride; padding |
| 9.2 | [Pooling and Downsampling](./section-02-pooling-and-downsampling.md) | Max pool; average pool; global pooling |
| 9.3 | [Convolutional Network Architecture Blocks](./section-03-convolutional-network-architecture-blocks.md) | Conv-BN-ReLU blocks; receptive field arithmetic |
| 9.4 | [Parameter Sharing and Equivariance](./section-04-parameter-sharing-and-equivariance.md) | Translation equivariance; weight tying |
| 9.5 | [Structured Outputs](./section-05-structured-outputs.md) | Fully convolutional networks; heatmap outputs |
| 9.6 | [Classic Architectures](./section-06-classic-architectures.md) | LeNet, AlexNet, VGG, ResNet skip connections |
| 9.7 | [Large-Scale CNN Training](./section-07-large-scale-cnn-training.md) | Data parallelism; mixed precision preview |
| 9.8 | [Modern Variants](./section-08-modern-variants.md) | Inception chapters; depthwise separable; efficient nets |
| 9.9 | [Transfer Learning](./section-09-transfer-learning.md) | Frozen backbone; fine-tuning; feature extraction |

---

## Lab / Project

See also: [Lab 09](./section-lab-09-convolutional-networks.md)

**Lab 09: CNN Architectures on CIFAR-10**

Build a VGG-style and a ResNet-style CNN in PyTorch. Achieve >85% CIFAR-10 test accuracy. Visualize learned filters in the first conv layer. Fine-tune a pretrained ResNet on a small custom dataset and compare to training from scratch.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Image classification CNNs | Course 1, Chapter 10 — practical CNN training |
| Computer vision | Course 2, Chapter 25 — AIMA vision chapter |
| DCGAN and image generation | Course 4, Chapters 04, 10 — conv generators |

---

## Prerequisites

- [Chapter 08 — Optimization](../chapter-08-optimization/README.md)
- [Course 1 — Chapter 10: CNNs](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md)

---

## Self-Assessment

1. How does weight sharing reduce parameters in a conv layer?
2. What is the output size formula for conv with padding and stride?
3. Why do ResNet skip connections ease optimization of deep networks?
4. What is translation equivariance and why is it useful for images?
5. When should you freeze vs fine-tune a pretrained backbone?
6. How does max pooling provide translation invariance?
7. What is the difference between convolution and cross-correlation in DL frameworks?

---

**Previous:** [Chapter 08 — Optimization for Training Deep Models](../chapter-08-optimization/README.md)
**Next:** [Chapter 10 — Sequence Modeling: Recurrent and Recursive Nets](../chapter-10-sequence-modeling/README.md)
