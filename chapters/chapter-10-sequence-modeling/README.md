# Chapter 10: Sequence Modeling: Recurrent and Recursive Nets

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 10
> **Part:** Part II: Deep Networks — Modern Practice
> **Estimated time:** 12–14 hours
> **Prerequisites:** [Chapter 09 — Convolutional Networks](../chapter-09-convolutional-networks/README.md); [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)

---

## Chapter Overview

Many problems — language, speech, time series — are inherently sequential. This chapter introduces recurrent neural networks, the vanishing gradient problem, LSTM and GRU gating mechanisms, encoder-decoder architectures, and a preview of attention. You will build sequence models that handle variable-length inputs and generate structured outputs.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Formulate sequence modeling as unfolding a recurrent computation graph
2. Derive BPTT (backpropagation through time) and identify vanishing gradients
3. Implement LSTM and GRU cells and explain gating mechanisms
4. Build encoder-decoder models for sequence-to-sequence tasks
5. Apply teacher forcing and analyze exposure bias
6. Preview attention as an alternative to fixed context vectors
7. Compare RNNs to 1-D convolutions and Transformers for sequences

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 10.1 | [Unfolding Computational Graphs](./section-01-unfolding-computational-graphs.md) | Shared weights across time; truncated BPTT |
| 10.2 | [Vanishing and Exploding Gradients](./section-02-vanishing-and-exploding-gradients.md) | Gradient clipping; path length; gating solution |
| 10.3 | [LSTM Architecture](./section-03-lstm-architecture.md) | Forget, input, output gates; cell state; peephole variants |
| 10.4 | [GRU Architecture](./section-04-gru-architecture.md) | Reset and update gates; simplified gating |
| 10.5 | [Bidirectional RNNs](./section-05-bidirectional-rnns.md) | Forward-backward context; limitations for generation |
| 10.6 | [Encoder-Decoder Sequence Models](./section-06-encoder-decoder-sequence-models.md) | Context vector; variable-length I/O |
| 10.7 | [Attention Mechanism Preview](./section-07-attention-mechanism-preview.md) | Soft alignment; Bahdanau attention; Transformer bridge |
| 10.8 | [Recursive Neural Networks](./section-08-recursive-neural-networks.md) | Tree-structured data; compositionality |
| 10.9 | [Practical Sequence Training](./section-09-practical-sequence-training.md) | Padding, masking, packed sequences; teacher forcing |

---

## Lab / Project

See also: [Lab 10](./section-lab-10-sequence-modeling-recurrent-and-recursive-nets.md)

**Lab 10: Character-Level RNN Language Model**

Train an LSTM character-level language model on a text corpus. Generate samples at different temperatures. Implement a seq2seq model with attention for a simple reversal or translation task. Compare LSTM vs GRU training speed and perplexity.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| NLP pipelines | Course 1, Chapter 13 — text classification before sequence models |
| NLP and language models | Course 2, Chapters 23–24 — formal NLP and transformers |
| Autoregressive text generation | Course 4, Chapters 05, 09 — LSTM and GPT models |

---

## Prerequisites

- [Chapter 09 — Convolutional Networks](../chapter-09-convolutional-networks/README.md)
- [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md)

---

## Self-Assessment

1. Why do vanilla RNNs suffer from vanishing gradients?
2. What role does the LSTM cell state play?
3. How does teacher forcing affect training vs inference mismatch?
4. What problem does attention solve in encoder-decoder models?
5. When would bidirectional RNNs be inappropriate?
6. How does truncated BPTT trade off memory and gradient fidelity?
7. What are the limitations of RNNs compared to Transformers?

---

**Previous:** [Chapter 09 — Convolutional Networks](../chapter-09-convolutional-networks/README.md)
**Next:** [Chapter 11 — Practical Methodology](../chapter-11-practical-methodology/README.md)
