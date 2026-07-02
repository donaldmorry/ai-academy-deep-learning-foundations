# Chapter 12: Applications

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 12
> **Part:** Part II: Deep Networks — Modern Practice
> **Estimated time:** 10–12 hours
> **Prerequisites:** [Chapter 11 — Practical Methodology](../chapter-11-practical-methodology/README.md)

---

## Chapter Overview

Survey how deep learning is deployed at scale across domains. This chapter covers large-scale distributed training, computer vision applications, speech recognition, natural language processing, recommendation systems, and other domains. You will see how Parts I and II combine in real systems and identify gaps that Part III research addresses.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Describe strategies for large-scale and distributed deep learning
2. Survey state-of-the-art approaches in vision, speech, and NLP at publication time
3. Understand pipeline components: preprocessing, model, postprocessing, serving
4. Recognize domain-specific challenges (class imbalance, latency, privacy)
5. Connect application requirements to architecture and optimization choices
6. Identify limitations of supervised discriminative approaches in each domain
7. Prepare for Part III by noting open research problems in applications

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 12.1 | [Large-Scale Deep Learning](./section-01-large-scale-deep-learning.md) | Data parallelism; model parallelism; parameter servers |
| 12.2 | [Computer Vision Applications](./section-02-computer-vision-applications.md) | Detection, segmentation, pose; two-stage vs one-stage |
| 12.3 | [Speech Recognition](./section-03-speech-recognition.md) | Acoustic models; CTC; end-to-end ASR pipelines |
| 12.4 | [Natural Language Processing](./section-04-natural-language-processing.md) | Embeddings, parsing, MT; pre-BERT landscape |
| 12.5 | [Recommendation Systems](./section-05-recommendation-systems.md) | Embeddings; collaborative filtering with deep nets |
| 12.6 | [Other Applications](./section-06-other-applications.md) | Drug discovery, games, robotics, time series |
| 12.7 | [From Applications to Research](./section-07-from-applications-to-research.md) | Gaps motivating generative and representation learning |
| 12.8 | [Part II Synthesis](./section-08-part-ii-synthesis.md) | Review feedforward, CNN, RNN, optimization, methodology |

**Start here:** [Section 12.1 — Large-Scale Deep Learning](./section-01-large-scale-deep-learning.md)

---

## Lab / Project

**Lab 12: Domain Application Mini-Project**

Choose one domain (vision, speech, or NLP). Implement a complete pipeline from raw input to prediction using techniques from Chapters 06–11. Document architecture choices, training procedure, metrics, and failure modes. Propose one Part III research technique that could improve your system.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Object detection and face recognition | Course 1, Chapters 11–12 — applied vision |
| Deep learning for NLP and vision | Course 2, Chapters 24–25 — AIMA application chapters |
| Multimodal generative systems | Course 4, Chapter 13 — modern application frontier |

---

## Prerequisites

- [Chapter 11 — Practical Methodology](../chapter-11-practical-methodology/README.md)

---

## Self-Assessment

1. What are the tradeoffs between data and model parallelism?
2. How does CTC loss enable end-to-end speech recognition?
3. What limitations of supervised CNNs motivate generative models?
4. Why are recommendation systems naturally embedding-based?
5. Name two application domains where deep learning replaced hand-crafted pipelines.
6. What Part III topic would help with semi-supervised vision?
7. How does this chapter bridge Part II practice to Part III research?

---

**Previous:** [Chapter 11 — Practical Methodology](../chapter-11-practical-methodology/README.md)
**Next:** [Chapter 13 — Linear Factor Models](../chapter-13-linear-factor-models/README.md)
