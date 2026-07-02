# Section 12.4: Natural Language Processing

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 12.4  
> **Prerequisites:** [Section 12.3](./section-03-speech-recognition.md); [Chapter 10 - Sequence Modeling](../chapter-10-sequence-modeling/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## NLP as Sequence Modeling

Natural language processing applies [deep learning](../../GLOSSARY.md#deep-learning) to human languages. Goodfellow emphasizes that NLP requires specialized strategies: sequences of **discrete tokens** (words, subwords), extremely **high-dimensional sparse** vocabularies, and long-range dependencies.

Applications include machine translation, parsing, sentiment analysis, and question answering. At publication time, recurrent networks and word embeddings dominated; the principles (distributed representations, conditional language models) underpin modern transformers.
---

## n-gram Language Models

An **n-gram** model factorizes sequence probability with Markov order $n-1$:

$$
P(x_1, \ldots, x_\tau) = P(x_1, \ldots, x_{n-1}) \prod_{t=n}^{\tau} P(x_t \mid x_{t-n+1}, \ldots, x_{t-1})
$$
> **Readable form:** Probability of a sentence = product of each token given the previous n-1 tokens.

| n | Name | Tradeoff |
|---|------|----------|
| 1 | unigram | No context |
| 2 | bigram | Local context |
| 3 | trigram | Better, sparse table |

**Curse of dimensionality** explodes table size as $n$ grows - motivating neural language models.
---

## Word Embeddings and Distributed Representations

**Word2vec**, **GloVe**, and neural LM hidden states learn dense vectors where semantic similarity corresponds to geometric proximity. Goodfellow's figure 12.3 visualizes 2-D projections of word embeddings - analogies appear as vector offsets.

$$
\mathbf{e}_w \in \mathbb{R}^d, \quad \text{similarity}(w_1, w_2) \approx \cos(\mathbf{e}_{w_1}, \mathbf{e}_{w_2})
$$
> **Readable form:** Each word is a d-dimensional vector; similar words have similar directions.
---

## Neural Machine Translation (Pre-Transformer Era)

Encoder-decoder **seq2seq** with attention (Bahdanau et al.) replaced phrase-based statistical MT. Encoder summarizes source sentence; decoder generates target words conditioned on encoder states and prior outputs.

$$
P(y_j \mid y_{<j}, \mathbf{x}) = \text{softmax}\big(W \cdot \text{attention}(h_j, \{\mathbf{s}_i\})\big)
$$
> **Readable form:** Each target word probability depends on source representations via attention weights.

Goodfellow discusses **hierarchical softmax** and **importance sampling** for large vocabularies - still relevant for million-token LMs.
---

## Parsing, MT Evaluation, and Part III Gaps

Syntactic parsing benefits from structured prediction; MT uses BLEU (n-gram overlap) - imperfect but standard. Supervised NLP struggles with **low-resource languages**, **common sense**, and **compositionality** - gaps that motivate generative pretraining (BERT/GPT era, beyond the book) and [representation learning](../../GLOSSARY.md#representation-learning) in Part III.
---

## Worked Intuition Checklist

Before deploying any model from this section, walk through a minimal example by hand:

1. Write the key equation in your own symbols and verify dimensions.
2. Trace one forward pass on a toy input (scalar, 2×2, or short sequence).
3. Identify the preprocessing step most likely to differ between train and serve.
4. Name one failure mode Goodfellow warns about for this application domain.
5. State which Part III technique could address a limitation of pure supervised learning here.

| Debugging signal | Likely cause |
|------------------|--------------|
| Train great, deploy poor | Preprocessing or resolution skew |
| Metric flat despite capacity | Wrong loss or class imbalance |
| OOM at modest batch | Model parallel or checkpointing needed |
| Reconstruction perfect, useless h | Identity mapping or no bottleneck |

### Mini exercise

Pick one equation from this section and specialize it to batch size $B=2$ and feature dimension $d=3$. Write the shapes of every tensor in the forward pass.
---

## Historical Note (Goodfellow et al.)

The textbook documents the transition from hand-crafted pipelines to end-to-end [deep learning](../../GLOSSARY.md#deep-learning). Principles that remain valid:

1. Match model capacity to data and task complexity.
2. Exploit domain structure (convolution for images, recurrence for sequences).
3. Scale compute and data when algorithms plateau.
4. Recognize when [generative models](../../GLOSSARY.md#generative-model) or [unsupervised learning](../../GLOSSARY.md#unsupervised-learning) are needed.

Modern transformers and diffusion models extend these foundations rather than replacing them.
---

## Notation and Conventions

Follow [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md) and [GLOSSARY.md](../../GLOSSARY.md) throughout Course 3. Consistent notation lets you move between Chapters 12-14 and [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-01-generative-modeling/README.md) without relearning symbols.
---

## Self-Check Before Moving On

Without looking at the code example: state the main objective in words, list two tunable hyperparameters, explain one tradeoff row, and describe the link to the next section.

---

## Code Example

```python
import torch
import torch.nn as nn

class TinyLM(nn.Chapter):
    def __init__(self, vocab, dim=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.lstm = nn.LSTM(dim, dim, batch_first=True)
        self.out = nn.Linear(dim, vocab)
    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h)
```

---

## Implementation Notes for Practitioners

When translating Goodfellow's notation into PyTorch or JAX:

- Distinguish **batch** and **feature** dimensions in matmul.
- Use log-space for products of probabilities.
- Seed RNGs for reproducibility ([Chapter 11](../chapter-11-practical-methodology/README.md)).
- Serialize `preprocess_config` alongside `state_dict` for serving.

### Validation protocol

| Step | Action |
|------|--------|
| 1 | Hold out stratified validation set |
| 2 | Tune hyperparameters on val only |
| 3 | Report test metrics once at end |
| 4 | Document data version and model hash |

---

## Common Pitfalls

1. Treating padding tokens in loss.
2. Leakage from future tokens in LM training.
3. BLEU as sole quality metric.
4. Ignoring subword segmentation for rare words.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Large vocabulary | Hierarchical softmax / sampling | Full softmax every step |
| Low-resource MT | Multilingual pretrain | Monolingual n-grams only |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Text classification | [Course 1, Chapter 04](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-04-text-classification/README.md) |
| AIMA NLP | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-23-natural-language-processing/README.md) |
| LLMs | [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-09-transformers/README.md) |

---

## Key Takeaways

1. NLP models discrete token sequences with huge vocabularies.
2. n-grams are tractable but suffer curse of dimensionality.
3. Word embeddings give dense semantic representations.
4. Seq2seq + attention enabled neural machine translation.
5. Supervised NLP limits motivate generative pretraining.

---

## Reflection Questions

1. Why do n-grams fail at long context?
2. What does Word2vec capture geometrically?
3. How does attention fix encoder bottleneck?
4. What is hierarchical softmax for?
5. Which NLP gaps need unsupervised learning?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.12.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bahdanau, D., et al. (2014). Neural Machine Translation.
- [Course 4 LLMs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-09-transformers/README.md)

---

**Next:** [Section 12.5 - Recommendation Systems](./section-05-recommendation-systems.md)




---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
