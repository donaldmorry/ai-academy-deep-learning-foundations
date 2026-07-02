# Section 10.7: Attention Mechanism Preview

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.12, 12.4.5.1  
> **Prerequisites:** [Section 10.6](./section-06-encoder-decoder-sequence-models.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Fixed context vector $\mathbf{C}$ in [encoder-decoder](./section-06-encoder-decoder-sequence-models.md) models cannot faithfully summarize long inputs (Bahdanau et al., 2015). **Attention** replaces a single bottleneck with a **weighted average** over all encoder states — a differentiable soft lookup that lets the decoder focus on different input positions at each output step.

Goodfellow (§12.4.5.1): attention is "essentially a weighted average" — context $\mathbf{c}$ formed from encoder features $\mathbf{h}^{(t)}$ with weights $\alpha^{(t)} \in [0,1]$ concentrating on relevant time steps.

---

## From Bottleneck to Memory

**Encoder-decoder without attention:**

$$
\mathbf{C} = \mathbf{h}^{(n_x)} \quad \Rightarrow \quad P(y^{(t)} \mid \ldots, \mathbf{C})
$$
> **Readable form:** One vector must encode the entire source — information bottleneck.

**With attention:** store **all** encoder hidden states $\mathbf{h}^{(1)}, \ldots, \mathbf{h}^{(n_x)}$ as a memory bank. At decoder step $s$, compute context:

$$
\mathbf{c}^{(s)} = \sum_{t=1}^{n_x} \alpha_t^{(s)}\, \mathbf{h}^{(t)}
$$
> **Readable form:** Context at decode step $s$ = weighted sum of encoder states; weights depend on current decoder state.

---

## Bahdanau Attention (Additive)

**Alignment scores** (energy) between decoder state $\mathbf{s}^{(s)}$ and encoder state $\mathbf{h}^{(t)}$:

$$
e_t^{(s)} = \mathbf{v}^\top \tanh(W_s \mathbf{s}^{(s)} + W_h \mathbf{h}^{(t)})
$$
> **Readable form:** Score = learned function measuring how well encoder position $t$ matches decoder step $s$.

**Attention weights** (softmax over source positions):

$$
\alpha_t^{(s)} = \frac{\exp(e_t^{(s)})}{\sum_{t'=1}^{n_x} \exp(e_{t'}^{(s)})}
$$
> **Readable form:** Weights = softmax of scores — positive, sum to 1, peak at relevant positions.

**Context vector:**

$$
\mathbf{c}^{(s)} = \sum_{t=1}^{n_x} \alpha_t^{(s)}\, \mathbf{h}^{(t)}
$$
> **Readable form:** The total combines the indexed terms, so each relevant example, state, feature, or dimension contributes once.

Decoder then uses $[\mathbf{s}^{(s)}; \mathbf{c}^{(s)}]$ to predict $y^{(s)}$.

---

## Why Soft Attention Is Trainable

**Hard attention** (select one $\mathbf{h}^{(t)}$ by index) is non-differentiable — cannot backprop through discrete choices. **Soft attention** is a smooth approximation: all positions contribute, but weights near zero effectively ignore irrelevant states. Gradients flow to alignment parameters via softmax.

Goodfellow notes attention is **more expensive** than direct indexing ($O(n_x)$ per decoder step) but enables end-to-end learning.

---

## Three Components (Goodfellow, §12.4.5.1)

1. **Reader** — encodes raw input (e.g., source words) into feature vectors $\mathbf{h}^{(t)}$ per position.
2. **Memory** — stores the sequence of $\mathbf{h}^{(t)}$ for later retrieval (order not fixed at read time).
3. **Exploiter** — decoder sequentially performs the task, attending to one (or few) memory elements per step.

This pattern generalizes beyond NMT to image captioning, speech, and memory-augmented networks.

---

## Explicit Memory and NTM (§10.12)

Goodfellow connects attention to **explicit memory** architectures:

- **Memory networks** (Weston et al., 2014) — addressable memory cells.
- **Neural Turing Machine** (Graves et al., 2014) — learn read/write without supervision via soft attention.
- **NTM read:** weighted average of memory cells; **write:** modify multiple cells by attention weights.

[LSTM](../../GLOSSARY.md#lstm)/[GRU](../../GLOSSARY.md#gru) cells are scalar/vector memory; NTMs extend to **external** memory with content-based addressing — same soft weighting principle as Bahdanau attention.

Neural networks excel at **implicit** knowledge but struggle to memorize isolated facts (Graves et al., 2014). Attention provides **intentional** read access to stored representations.

---

## Intuition: Spotlight on a Transcript

Without attention, the decoder consults one sticky note ($\mathbf{C}$). With attention, the decoder shines a **spotlight** along the full encoder transcript at each output word — high weight on the aligned source word, lower on others. Translating "chat" after "le" in French looks back at "chat" with high $\alpha_t$.

---

## NumPy: Bahdanau Attention Step

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def bahdanau_attention(dec_state, enc_states, W_s, W_h, v):
    """
    dec_state: (hidden_dec,)
    enc_states: (n_x, hidden_enc)
    W_s: (attn_dim, hidden_dec), W_h: (attn_dim, hidden_enc), v: (attn_dim,)
    Returns context (hidden_enc,), alpha (n_x,)
    """
    n_x = enc_states.shape[0]
    # Project decoder state and each encoder state
    dec_proj = W_s @ dec_state           # (attn_dim,)
    scores = np.zeros(n_x)
    for t in range(n_x):
        h_proj = W_h @ enc_states[t]
        scores[t] = v @ np.tanh(dec_proj + h_proj)

    alpha = softmax(scores)
    context = alpha @ enc_states         # weighted average
    return context, alpha

# Setup
n_x, hidden_enc, hidden_dec, attn_dim = 6, 8, 10, 12
np.random.seed(2)
enc_states = np.random.randn(n_x, hidden_enc) * 0.1
dec_state = np.random.randn(hidden_dec) * 0.1

W_s = 0.01 * np.random.randn(attn_dim, hidden_dec)
W_h = 0.01 * np.random.randn(attn_dim, hidden_enc)
v = 0.01 * np.random.randn(attn_dim)

context, alpha = bahdanau_attention(dec_state, enc_states, W_s, W_h, v)
print("Attention weights:", alpha.round(3))
print("Sum alpha:", alpha.sum().round(6))
print("Context shape:", context.shape)
```

---

## NumPy: Multi-Step Decoder with Attention

```python
def decode_with_attention(enc_states, dec_init, n_steps, params):
    h = dec_init.copy()
    contexts, alphas = [], []
    for s in range(n_steps):
        c, a = bahdanau_attention(h, enc_states,
                                    params['W_s'], params['W_h'], params['v'])
        contexts.append(c)
        alphas.append(a)
        # Simplified decoder update: concat context
        h = np.tanh(params['W_d'] @ np.concatenate([h, c]))
    return np.stack(contexts), np.stack(alphas)

params = {'W_s': W_s, 'W_h': W_h, 'v': v,
          'W_d': 0.01 * np.random.randn(hidden_dec, hidden_dec + hidden_enc)}
ctx, attn = decode_with_attention(enc_states, dec_state, 4, params)
print("Per-step attention peaks:", attn.argmax(axis=1))
```

---

## Worked Example: Aligning "chat" ↔ "cat"

Source (French): `le chat` → Target (English): `the cat`

| Decoder step | Output | High $\alpha_t$ on |
|--------------|--------|-------------------|
| 1 | "the" | "le" |
| 2 | "cat" | "chat" |

Alignment emerges from training — no hand-built phrase table. Visualization of $\alpha_t^{(s)}$ matrices is a standard NMT diagnostic.

---

## Bridge to Transformers

Attention in [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) decoders is **sequential** — one output at a time, $O(n_y \cdot n_x)$. [Transformers](../../GLOSSARY.md#transformer) ([Course 2, Chapter 24](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-24-deep-learning-nlp/README.md)) apply **self-attention** in parallel over all positions — attention becomes the primary mechanism, recurrence removed.

| Aspect | RNN + Attention | Transformer |
|--------|-----------------|-------------|
| Encoder | Recurrent | Self-attention |
| Parallelism | Limited | High |
| Long range | Via attention | Via attention |
| Position info | Order in RNN | Positional encoding |

This section previews the idea; full treatment in Course 2.

---

## Common Mistakes

1. **Attention without encoder state storage** — must keep all $\mathbf{h}^{(t)}$, not just final state.
2. **Softmax over wrong axis** — normalize over source positions $t$, not batch.
3. **Assuming attention fixes all long-sequence issues** — compute grows with $n_x \times n_y$.
4. **Confusing attention with [bidirectional RNNs](./section-05-bidirectional-rnns.md)** — bi-RNN encodes context; attention selects from encoder outputs.
5. **Hard attention without REINFORCE** — discrete choices need reinforcement-style gradients.

---

## Connections

| Topic | Link |
|-------|------|
| Encoder-decoder bottleneck | [Section 10.6](./section-06-encoder-decoder-sequence-models.md) |
| Explicit memory / LSTM cells | [Section 10.3](./section-03-lstm-architecture.md) |
| Transformers | [Course 2, Chapter 24](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-24-deep-learning-nlp/README.md) |
| Image captioning attention | Xu et al. (2015); [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md) |
| Lab 10 seq2seq + attention | [Lab 10](./section-lab-10-sequence-modeling-recurrent-and-recursive-nets.md) |

---

## Key Takeaways

1. Attention replaces fixed $\mathbf{C}$ with per-step weighted averages over encoder states.
2. Softmax weights $\alpha_t^{(s)}$ provide differentiable soft alignment.
3. Bahdanau (additive) attention uses $\mathbf{v}^\top \tanh(W_s \mathbf{s} + W_h \mathbf{h})$.
4. Same soft-addressing principle underlies NTMs and memory networks (§10.12).
5. Transformers scale attention to full parallel sequence modeling.

---

## Reflection Questions

1. Why is hard indexing of $\mathbf{h}^{(t)}$ incompatible with standard backprop?
2. How does attention cost scale with source and target length?
3. What problem does explicit memory (NTM) solve beyond seq2seq attention?
4. When might a fixed $\mathbf{C}$ still suffice?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 10.12, 12.4.5.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR*.
- Graves, A., et al. (2014). Neural Turing machines. *arXiv:1410.5401*.
- Vaswani, A., et al. (2017). Attention is all you need. *NIPS*.

---

**Previous:** [Section 10.6 — Encoder-Decoder Sequence Models](./section-06-encoder-decoder-sequence-models.md)  
**Next:** [Section 10.8 — Recursive Neural Networks](./section-08-recursive-neural-networks.md)



