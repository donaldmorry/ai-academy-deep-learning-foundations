# Section 10.6: Encoder-Decoder Sequence Models

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.4  
> **Prerequisites:** [Section 10.5](./section-05-bidirectional-rnns.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Many tasks map **variable-length input** to **variable-length output** with $n_x \neq n_y$: speech recognition, machine translation, question answering. The **encoder-decoder** (sequence-to-sequence) architecture (Cho et al., 2014; Sutskever et al., 2014) combines:

1. **Encoder** — [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) reads $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n_x)}$, produces context $\mathbf{C}$.
2. **Decoder** — separate [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) conditioned on $\mathbf{C}$ generates $\mathbf{y}^{(1)}, \ldots, \mathbf{y}^{(n_y)}$.

Both networks are trained **jointly** to maximize:

$$
\log P\big(y^{(1)}, \ldots, y^{(n_y)} \mid x^{(1)}, \ldots, x^{(n_x)}\big)
$$
> **Readable form:** Log-probability of entire output sequence given entire input sequence.

---

## Context Vector

The **context** $\mathbf{C}$ summarizes the input sequence. Simplest choice:

$$
\mathbf{C} = \mathbf{h}^{(n_x)}
$$
> **Readable form:** Context = final hidden state of the encoder RNN.

$\mathbf{C}$ may be a single vector or a sequence of vectors. It is the **bottleneck** through which all input information must pass to the decoder.

**Decoder conditioning** (Goodfellow, §10.2.4):

| Method | How $\mathbf{C}$ enters decoder |
|--------|--------------------------------|
| Initial state | $\mathbf{h}^{(0)}_{\text{dec}} = \mathbf{C}$ |
| Per-step input | $\mathbf{x}^{(t)}_{\text{dec}} = \mathbf{C}$ every step |
| Combined | Both initial state and repeated input |

Encoder and decoder **hidden sizes need not match** — a projection layer can map $\mathbf{C}$ to decoder dimension.

---

## Architecture Diagram (Fig. 10.12)

```
Input:  x(1)  x(2)  ...  x(nx)
          ↓     ↓         ↓
        [ Encoder RNN ]  →  C  →  [ Decoder RNN ]  →  y(1)  y(2)  ...  y(ny)
```

The encoder is often **bidirectional** ([Section 10.5](./section-05-bidirectional-rnns.md)); the decoder is **causal** (autoregressive).

---

## Training Objective Decomposition

By the chain rule:

$$
\log P(\mathbf{y} \mid \mathbf{x}) = \sum_{t=1}^{n_y} \log P\big(y^{(t)} \mid y^{(1)}, \ldots, y^{(t-1)}, \mathbf{C}\big)
$$
> **Readable form:** Log-likelihood = sum of log-probabilities of each output token given previous outputs and context.

Each step is a classification problem over the output vocabulary (softmax). Loss is negative log-likelihood summed over decoder time steps.

---

## The Fixed-Context Bottleneck

Goodfellow and Bahdanau et al. (2015) observe: a **fixed-size** $\mathbf{C}$ cannot adequately summarize **long** input sequences. Information from early encoder steps must be compressed into the same vector as late steps — especially harmful for translation of long sentences.

**Symptoms:**

- Decoder ignores parts of input ("attention deficit").
- BLEU/perplexity degrades as source length increases.

**Solution preview:** variable-length context + [attention](./section-07-attention-mechanism-preview.md) (Bahdanau et al., 2015; Goodfellow §12.4.5.1).

---

## Historical Impact

| System | Contribution |
|--------|--------------|
| Cho et al. (2014) | RNN encoder-decoder; scored phrase-table candidates |
| Sutskever et al. (2014) | Standalone seq2seq; state-of-the-art translation |
| Bahdanau et al. (2015) | Attention over encoder states |

Seq2seq established [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) as the dominant NMT paradigm before Transformers ([Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/README.md)).

---

## Intuition: Interpreter Analogy

The **encoder** is an interpreter listening to a full speech in Language A, taking notes into a **fixed notebook** ($\mathbf{C}$). The **decoder** speaks Language B from that notebook, one word at a time. If the speech is long, the notebook overflows — details drop. **Attention** ([Section 10.7](./section-07-attention-mechanism-preview.md)) lets the decoder flip back to the full transcript at each word.

---

## NumPy: Minimal Seq2Seq Forward Pass

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def rnn_encode(x_seq, U, W, b):
    h = np.zeros(W.shape[0])
    for x in x_seq:
        h = np.tanh(b + W @ h + U @ x)
    return h  # context C

def rnn_decode_step(h_dec, y_prev_emb, C, U, W, W_y, b, V, c):
    """One decoder step. y_prev_emb: embedding of previous output token."""
    inp = np.concatenate([y_prev_emb, C]) if C.ndim == 1 else y_prev_emb
    # Simplified: decoder input = [y_emb; C]
    U_dec = np.hstack([U, np.eye(len(C))[:U.shape[1], :len(C)]])  # demo only
    a = b + W @ h_dec + U @ np.concatenate([y_prev_emb, C])
    h_new = np.tanh(a)
    logits = c + V @ h_new
    return h_new, softmax(logits)

# Dimensions
enc_in, dec_emb, hidden, vocab = 4, 6, 8, 10
np.random.seed(1)

U_enc = 0.01 * np.random.randn(hidden, enc_in)
W_enc = 0.01 * np.random.randn(hidden, hidden)
b_enc = np.zeros(hidden)

U_dec = 0.01 * np.random.randn(hidden, dec_emb + hidden)
W_dec = 0.01 * np.random.randn(hidden, hidden)
b_dec = np.zeros(hidden)
V_dec = 0.01 * np.random.randn(vocab, hidden)
c_dec = np.zeros(vocab)

# Encode source (3 steps)
src = [np.random.randn(enc_in) for _ in range(3)]
C = rnn_encode(src, U_enc, W_enc, b_enc)
print("Context vector shape:", C.shape)

# Decode 4 steps (teacher forcing: random prev embeddings)
h_dec = C.copy()  # init from context
y_emb = np.random.randn(dec_emb)
for t in range(4):
    h_dec, probs = rnn_decode_step(h_dec, y_emb, C, U_dec, W_dec,
                                    None, b_dec, V_dec, c_dec)
    y_emb = np.random.randn(dec_emb)  # would be embed(argmax) in practice
    print(f"decode t={t}: top token prob={probs.max():.3f}")
```

---

## Worked Example: Sequence Reversal

Input: `[1, 2, 3]` → Output: `[3, 2, 1]`. $n_x = n_y = 3$ but mapping is nontrivial.

| Step | Encoder $\mathbf{h}$ | Context $\mathbf{C}$ | Decoder predicts |
|------|------------------------|----------------------|------------------|
| After read | absorbs 1, 2, 3 | $\mathbf{h}^{(3)}$ encodes order | — |
| $t=1$ | — | $\mathbf{C}$ | 3 |
| $t=2$ | — | $\mathbf{C}$ | 2 |
| $t=3$ | — | $\mathbf{C}$ | 1 |

Short sequences fit in $\mathbf{C}$; long sequences motivate attention. See [Lab 10](./section-lab-10-sequence-modeling-recurrent-and-recursive-nets.md).

---

## [Teacher Forcing](../../GLOSSARY.md#teacher-forcing) in Decoders

During training, decoder input at $t$ is **ground-truth** $y^{(t-1)}$, not model prediction ([Section 10.9](./section-09-practical-sequence-training.md)). Maximum likelihood dictates feeding true previous outputs when output-recurrence exists.

At inference: feed model's own predictions → **exposure bias** if training always used teacher forcing.

---

## Encoder-Decoder vs Other Patterns

| Pattern | Input len | Output len | Example |
|---------|-----------|------------|---------|
| Seq-to-same (Fig. 10.3) | $\tau$ | $\tau$ | POS tagging |
| Seq-to-one (Fig. 10.5) | $\tau$ | 1 | Sentiment |
| **Seq-to-seq** (Fig. 10.12) | $n_x$ | $n_y$ | Translation |

---

## Common Mistakes

1. **Bidirectional decoder** — cannot access future outputs at test time.
2. **Ignoring `<EOS>` token** — decoder needs an end-of-sequence symbol to stop.
3. **Same vocabulary for encoder/decoder** — translation uses separate source/target vocabs.
4. **Expecting fixed $\mathbf{C}$ to scale to 200+ tokens** — add attention.
5. **Not masking padding in loss** — padded decoder steps skew gradients ([Section 10.9](./section-09-practical-sequence-training.md)).

---

## Connections

| Topic | Link |
|-------|------|
| Bidirectional encoder | [Section 10.5](./section-05-bidirectional-rnns.md) |
| Attention fix | [Section 10.7](./section-07-attention-mechanism-preview.md) |
| Teacher forcing | [Section 10.9](./section-09-practical-sequence-training.md) |
| [Encoder-decoder](../../GLOSSARY.md#encoder-decoder) glossary | Course 1, Chapter 13 |
| Transformers | [Course 2, Chapter 24](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-24-deep-learning-nlp/README.md) |

---

## Key Takeaways

1. Encoder-decoder maps variable-length input to variable-length output via context $\mathbf{C}$.
2. $\mathbf{C}$ is typically the encoder's final hidden state — a fixed-size bottleneck.
3. Decoder is autoregressive; trained with joint log-likelihood over output sequence.
4. Long inputs expose bottleneck limits — attention is the standard remedy.
5. Encoder often bidirectional; decoder always causal.

---

## Reflection Questions

1. Why must $n_x$ and $n_y$ be allowed to differ for translation?
2. What information is lost when $\mathbf{C} = \mathbf{h}^{(n_x)}$ only?
3. How does teacher forcing change the decoder's training inputs?
4. When is seq-to-same (not encoder-decoder) the right architecture?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder. *EMNLP*.
- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NIPS*.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR*.

---

**Previous:** [Section 10.5 — Bidirectional RNNs](./section-05-bidirectional-rnns.md)  
**Next:** [Section 10.7 — Attention Mechanism Preview](./section-07-attention-mechanism-preview.md)



