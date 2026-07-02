# Section 10.5: Bidirectional RNNs

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.3  
> **Prerequisites:** [Section 10.4](./section-04-gru-architecture.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Standard [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) are **causal**: hidden state $\mathbf{h}^{(t)}$ summarizes only the **past** $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(t)}$. Many tasks need **future context** too — speech phoneme disambiguation, handwriting, and sequence labeling depend on what comes *after* position $t$.

**Bidirectional RNNs** (Schuster & Paliwal, 1997) run two recurrent networks: one **forward** from $t=1$ to $\tau$, one **backward** from $t=\tau$ to $1$. Output at $t$ combines both directions without a fixed-size lookahead buffer.

---

## Architecture

| Sub-network | State | Direction | Captures |
|-------------|-------|-----------|----------|
| Forward | $\mathbf{h}^{(t)}$ | $1 \to \tau$ | Past + present |
| Backward | $\mathbf{g}^{(t)}$ | $\tau \to 1$ | Future + present |

**Combined representation** at time $t$ (typical):

$$
\mathbf{o}^{(t)} = f\big(\mathbf{h}^{(t)}, \mathbf{g}^{(t)}\big)
$$
> **Readable form:** Output = function of forward state and backward state — often concatenation $[\mathbf{h}^{(t)}; \mathbf{g}^{(t)}]$ followed by an affine layer.

Goodfellow (Fig. 10.11): $\mathbf{o}^{(t)}$ is most sensitive to inputs **around** time $t$, with access to unbounded past and future through the two recurrent summaries.

---

## Forward and Backward Recurrence

**Forward** (same as standard [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn)):

$$
\mathbf{h}^{(t)} = f\big(\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}; \boldsymbol{\theta}_h\big)
$$
> **Readable form:** Forward hidden state from previous forward state and current input.

**Backward:**

$$
\mathbf{g}^{(t)} = f\big(\mathbf{g}^{(t+1)}, \mathbf{x}^{(t)}; \boldsymbol{\theta}_g\big)
$$
> **Readable form:** Backward hidden state from next backward state and current input — processes sequence in reverse.

$\boldsymbol{\theta}_h$ and $\boldsymbol{\theta}_g$ may be shared or separate; in practice often **separate** weights for flexibility.

---

## When to Use Bidirectional RNNs

**Appropriate (full sequence available at once):**

- Speech recognition (Graves et al., 2013)
- Handwriting recognition (Graves & Schmidhuber, 2009)
- Part-of-speech tagging, NER
- Machine translation **encoding** (not autoregressive decoding)

**Inappropriate:**

- **Autoregressive generation** — future tokens unknown at inference.
- Real-time streaming with strict latency — cannot wait for sequence end.
- Causal language modeling $P(x^{(t)} \mid x^{(<t)})$ — using future is leakage.

Rule: bidirectional for **encoding / labeling**; unidirectional for **generation**.

---

## Speech Recognition Motivation

Goodfellow's example: the correct phoneme for a sound may depend on **co-articulation** (next phonemes) and **lexical context** (nearby words). Two acoustically plausible word interpretations may require looking far into past **and** future. A causal [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) with fixed lookahead cannot match bidirectional context.

---

## 2-D Extension: Four-Way RNNs

For images, four [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) can sweep **up, down, left, right** across a 2-D grid. Output $\mathbf{O}_{i,j}$ captures local and long-range lateral interactions within a feature map (Visin et al., 2015; Kalchbrenner et al., 2015).

Compared to convolutional networks ([Chapter 09](../chapter-09-convolutional-networks/README.md)):

| Aspect | Conv | 2-D RNN |
|--------|------|---------|
| Local interactions | Efficient kernels | Bottom-up conv + recurrence |
| Long-range | Stacked layers / dilation | Recurrent carry across map |
| Cost | Lower | Higher |

Forward equations can be written as convolution (bottom-up input) plus recurrent lateral propagation.

---

## Intuition: Reading a Sentence Twice

A causal [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) reads left-to-right, accumulating memory — like reading a book without peeking ahead. A bidirectional model reads left-to-right **and** right-to-left, then fuses both readings at each word — like reading a sentence, then re-reading backward to resolve ambiguous words using what you learned on the second pass.

---

## NumPy: Bidirectional Forward Pass

```python
import numpy as np

def tanh_rnn_forward(x_seq, U, W, b, h0=None):
    """Causal RNN: returns states shape (T, hidden)."""
    T = len(x_seq)
    hidden = W.shape[0]
    h = np.zeros(hidden) if h0 is None else h0.copy()
    states = []
    for t in range(T):
        h = np.tanh(b + W @ h + U @ x_seq[t])
        states.append(h.copy())
    return np.stack(states)

def bidirectional_forward(x_seq, params_fwd, params_bwd, merge='concat'):
    """
    params_*: dict with U, W, b
    merge: 'concat' or 'sum'
    """
    h_fwd = tanh_rnn_forward(x_seq, **params_fwd)
    h_bwd = tanh_rnn_forward(x_seq[::-1], **params_bwd)[::-1]  # reverse time

    if merge == 'concat':
        return np.concatenate([h_fwd, h_bwd], axis=1), h_fwd, h_bwd
    return h_fwd + h_bwd, h_fwd, h_bwd

# Toy sequence: T=5, input_dim=3, hidden=4
T, input_dim, hidden = 5, 3, 4
np.random.seed(0)

def rand_params():
    return {
        'U': 0.01 * np.random.randn(hidden, input_dim),
        'W': 0.01 * np.random.randn(hidden, hidden),
        'b': np.zeros(hidden),
    }

x_seq = [np.random.randn(input_dim) for _ in range(T)]
combined, hf, hb = bidirectional_forward(x_seq, rand_params(), rand_params())
print("Forward states:", hf.shape)      # (5, 4)
print("Combined:", combined.shape)      # (5, 8) with concat
print("At t=2, forward vs backward norms:",
      np.linalg.norm(hf[2]).round(3), np.linalg.norm(hb[2]).round(3))
```

---

## NumPy: Tagging Head on Combined States

```python
def sequence_tagging_logits(x_seq, params_fwd, params_bwd, W_out, b_out):
    """Per-step classification logits from bidirectional states."""
    combined, _, _ = bidirectional_forward(x_seq, params_fwd, params_bwd)
    # combined: (T, 2*hidden), W_out: (num_tags, 2*hidden)
    return combined @ W_out.T + b_out

num_tags = 7
W_out = 0.01 * np.random.randn(num_tags, 2 * hidden)
b_out = np.zeros(num_tags)
logits = sequence_tagging_logits(x_seq, rand_params(), rand_params(), W_out, b_out)
print("Tag logits shape:", logits.shape)  # (5, 7)
```

---

## Worked Example: Ambiguous Homograph

Word: "**read**" (present tense vs past tense). Causal model at "read" sees only prior context. Bidirectional model at "read" also sees "yesterday" (future in left-to-right order) via $\mathbf{g}^{(t)}$, disambiguating past tense.

| Model | Context at "read" | Prediction |
|-------|-------------------|------------|
| Unidirectional | "... I will" | present |
| Bidirectional | "... I will" + "the book tomorrow" | depends on full fusion |

---

## Training Considerations

- **Whole sequence required** before backward pass begins — batch by padding ([Section 10.9](./section-09-practical-sequence-training.md)).
- **Doubled parameters** (if weights not tied) — forward and backward stacks.
- **Works with [LSTM](../../GLOSSARY.md#lstm) / [GRU](../../GLOSSARY.md#gru)** — replace tanh cells in code above.
- Encoder in [encoder-decoder](./section-06-encoder-decoder-sequence-models.md) models is often bidirectional; decoder remains causal.

---

## Common Mistakes

1. **Bidirectional decoder for translation** — cannot access future output tokens at generation time.
2. **Data leakage in time-series forecasting** — backward pass sees future targets if not careful with train/test splits.
3. **Forgetting to reverse backward outputs** — must align $\mathbf{g}^{(t)}$ with same $t$ as $\mathbf{h}^{(t)}$.
4. **Concatenating without adjusting downstream layer input dim** — output size is $2 \times$ hidden.
5. **Using bidirectional for online speech** — latency constraints may forbid full utterance buffering.

---

## Connections

| Topic | Link |
|-------|------|
| Unfolding / causal RNN | [Section 10.1](./section-01-unfolding-computational-graphs.md) |
| Encoder-decoder (bidirectional encoder) | [Section 10.6](./section-06-encoder-decoder-sequence-models.md) |
| Attention over encoder states | [Section 10.7](./section-07-attention-mechanism-preview.md) |
| CNNs on sequences | [Chapter 09](../chapter-09-convolutional-networks/README.md) |
| NLP tagging | [Course 1, Chapter 13](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-13-natural-language-processing/README.md) |

---

## Key Takeaways

1. Bidirectional RNNs combine forward $\mathbf{h}^{(t)}$ and backward $\mathbf{g}^{(t)}$ for whole-sequence context.
2. Essential for labeling and encoding when future inputs are available.
3. Not suitable for autoregressive generation — decoder must stay causal.
4. Extendable to 2-D grids with four directional RNNs.
5. Typically paired with [LSTM](../../GLOSSARY.md#lstm) or [GRU](../../GLOSSARY.md#gru) cells in modern pipelines.

---

## Reflection Questions

1. Why can a bidirectional encoder be used with a unidirectional decoder in NMT?
2. How does bidirectional context differ from a causal RNN with window size $k$?
3. What breaks if you train bidirectional on streaming data one token at a time?
4. When would a 1-D CNN be preferable to a bidirectional RNN?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE TSP*.
- Graves, A., & Schmidhuber, J. (2005). Framewise phoneme classification with bidirectional LSTM and other neural network architectures. *Neural Networks*.

---

**Previous:** [Section 10.4 — GRU Architecture](./section-04-gru-architecture.md)  
**Next:** [Section 10.6 — Encoder-Decoder Sequence Models](./section-06-encoder-decoder-sequence-models.md)



