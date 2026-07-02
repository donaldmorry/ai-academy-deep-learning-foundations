# Section 10.9: Practical Sequence Training

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.2.1, 10.11  
> **Prerequisites:** [Sections 10.1–10.8](./section-01-unfolding-computational-graphs.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Theory from earlier sections — unfolding, gating, attention — must survive contact with **batched tensors**, **variable lengths**, and **train/test mismatches**. This section covers practical training mechanics: [teacher forcing](../../GLOSSARY.md#teacher-forcing), padding and masking, truncated BPTT, and [gradient clipping](../../GLOSSARY.md#vanishing-gradient) — the toolkit that makes [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn)/[LSTM](../../GLOSSARY.md#lstm)/[GRU](../../GLOSSARY.md#gru) models train reliably.

---

## Minibatches of Variable-Length Sequences

Goodfellow (§10.1): recurrent networks operate on minibatches where each example has its own length $\tau$. We pad shorter sequences to $\tau_{\max}$ in a batch and track true lengths for masking.

| Tensor | Shape (typical) | Content |
|--------|-----------------|---------|
| `inputs` | `(batch, T_max, features)` | Padded token embeddings |
| `lengths` | `(batch,)` | True length per example |
| `mask` | `(batch, T_max)` | 1 on real steps, 0 on pad |

**Never** let padding tokens contribute to loss or state updates without masking.

---

## Padding and Masking

**Loss mask** — zero out padded positions:

$$
\mathcal{L} = \frac{1}{\sum_i \tau_i} \sum_i \sum_{t=1}^{\tau_i} \mathcal{L}^{(t)}_i
$$
> **Readable form:** Average loss only over real tokens, not pad symbols.

```python
import numpy as np

def masked_sequence_loss(per_step_losses, lengths):
    """
    per_step_losses: (batch, T_max)
    lengths: (batch,) integer true lengths
    """
    batch, T_max = per_step_losses.shape
    mask = np.zeros((batch, T_max))
    for i, L in enumerate(lengths):
        mask[i, :L] = 1.0
    return (per_step_losses * mask).sum() / mask.sum()
```

---

## Packed Sequences (Concept)

Frameworks (PyTorch `pack_padded_sequence`, TensorFlow `RaggedTensor`) skip pad computation in [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) cells — saves FLOPs and prevents pad positions from affecting hidden states. Conceptually equivalent to masked recurrence.

---

## Teacher Forcing (§10.2.1)

For models with **output → hidden** connections, maximum likelihood training feeds **ground-truth** $y^{(t)}$ as input at step $t+1$, not the model's prediction.

Two-step likelihood decomposition:

$$
\log P(y^{(1)}, y^{(2)} \mid \mathbf{x}) = \log P(y^{(1)} \mid \mathbf{x}) + \log P(y^{(2)} \mid y^{(1)}, \mathbf{x})
$$
> **Readable form:** Train each step with correct previous outputs — illustrated in Goodfellow Fig. 10.6.

**Applies when:** decoder autoregressively conditions on previous outputs ([encoder-decoder](./section-06-encoder-decoder-sequence-models.md)).

**Advantage:** steps decouple for output-recurrence-only models — parallelizable per-step training.

**Disadvantage — exposure bias:** at inference, model sees its **own** outputs, which may differ from training distribution. Errors compound (open-loop generation).

---

## Mitigating Exposure Bias

Goodfellow describes strategies:

1. **Scheduled sampling** (Bengio et al., 2015) — randomly use model predictions vs ground truth as input; curriculum increases prediction use over training.
2. **Free-running segments** — train to recover after several self-generated steps.
3. **Beam search at inference** — not training fix, but reduces greedy error accumulation.

Hidden-to-hidden [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) always need BPTT regardless of teacher forcing.

---

## Truncated BPTT

For length-$T$ sequences with large $T$, backprop through all $T$ steps is memory-heavy. **Truncated BPTT:**

1. Forward through $k$ steps (chunk size).
2. Backward only through those $k$ steps.
3. Detach hidden state; continue next chunk.

Tradeoff: gradients do not flow beyond $k$ steps within one backward pass — acceptable when [LSTM](../../GLOSSARY.md#lstm) or attention carry long-range signal.

| [Hyperparameter](../../GLOSSARY.md#hyperparameter) | Typical range |
|----------------|---------------|
| BPTT truncate $k$ | 20–50 (task-dependent) |
| Sequence length $T$ | 128–512 (NMT); longer with memory tricks |

---

## Gradient Clipping in Practice (§10.11.1)

Apply before optimizer step:

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\left(1,\; \frac{v}{\|\mathbf{g}\|}\right)
$$
> **Readable form:** Scale gradient down if norm exceeds threshold $v$.

```python
def clip_grad_norm(param_grads, max_norm=5.0):
    norm = np.sqrt(sum(np.sum(g**2) for g in param_grads))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-8)
        return [g * scale for g in param_grads], norm
    return param_grads, norm
```

**Typical [hyperparameters](../../GLOSSARY.md#hyperparameter):** `max_norm` 1–10; learning rate 0.001–1.0 (often lower for [LSTM](../../GLOSSARY.md#lstm)); orthogonal or Xavier init for recurrent weights.

Sutskever et al. (2014) used 4-layer LSTM, careful init (spectral radius ~1.2), and learning rate schedule — SGD without exotic second-order methods.

---

## Information-Flow Regularization (§10.11.2)

Pascanu et al. (2013) penalize shrinking backprop through hidden states — encourages $\|\partial \mathbf{h}^{(t)} / \partial \mathbf{h}^{(t-1)}\|$ to preserve gradient magnitude. Less common in modern frameworks than gated architectures + clipping, but documented in Goodfellow as complementary to norm clipping for exploding gradients.

---

## End-to-End Training Checklist

| Step | Action |
|------|--------|
| 1 | Tokenize; build vocab with `<PAD>`, `<UNK>`, `<SOS>`, `<EOS>` |
| 2 | Pad batches; store `lengths` |
| 3 | Mask loss at pad positions |
| 4 | Encoder: often bidirectional [LSTM](../../GLOSSARY.md#lstm)/[GRU](../../GLOSSARY.md#gru) |
| 5 | Decoder: teacher forcing during train; greedy/beam at test |
| 6 | Clip gradients; monitor train/val perplexity |
| 7 | Truncate BPTT if OOM |

---

## NumPy: Teacher-Forced Decoder Loop

```python
def teacher_forced_decoder_loss(targets, decode_fn, h0, C):
    """
    targets: list of int token ids, length n_y
    decode_fn(h, y_prev, C) -> (h_new, logits)
    """
    h = h0.copy()
    total_nll = 0.0
    y_prev = 0  # <SOS> token id

    for t, y_true in enumerate(targets):
        h, logits = decode_fn(h, y_prev, C)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        total_nll -= np.log(probs[y_true] + 1e-12)
        y_prev = y_true   # teacher forcing: use ground truth

    return total_nll / len(targets)

# vs free-running (inference mode)
def free_running_generate(decode_fn, h0, C, max_steps, sample_fn):
    h, y_prev = h0.copy(), 0
    outputs = []
    for _ in range(max_steps):
        h, logits = decode_fn(h, y_prev, C)
        y = sample_fn(logits)
        outputs.append(y)
        y_prev = y          # model's own prediction
        if y == 1:          # <EOS>
            break
    return outputs
```

---

## NumPy: Batch Padding Utility

```python
def pad_sequences(sequences, pad_value=0):
    """sequences: list of 1D arrays. Returns padded (batch, T_max) and lengths."""
    lengths = [len(s) for s in sequences]
    T_max = max(lengths)
    batch = len(sequences)
    dim = sequences[0].shape[-1] if sequences[0].ndim > 1 else 1

    if dim == 1:
        out = np.full((batch, T_max), pad_value, dtype=np.float64)
        for i, s in enumerate(sequences):
            out[i, :len(s)] = s
    else:
        out = np.zeros((batch, T_max, dim))
        for i, s in enumerate(sequences):
            out[i, :len(s)] = s

    return out, np.array(lengths)

seqs = [np.array([1, 2, 3]), np.array([4, 5]), np.array([6, 7, 8, 9])]
padded, lens = pad_sequences(seqs, pad_value=-1)
print("Padded:\n", padded)
print("Lengths:", lens)
```

---

## Worked Example: Exposure Bias

Training with teacher forcing: decoder always sees correct prefix `the cat`.

At test, model emits `the a` after one error — distribution shift. Subsequent steps conditioned on **wrong** history never seen during training.

**Scheduled sampling** at step $t$: with probability $p_t$, use model prediction instead of truth; increase $p_t$ over epochs.

---

## Monitoring and Debugging

| Signal | Healthy | Problem |
|--------|---------|---------|
| Train perplexity | Steady decrease | Stuck → LR, init, clipping |
| Val perplexity | Tracks train | Gap → overfit; fix regularization |
| Gradient norm | Stable, $< v$ | Frequent clips → lower LR or $v$ |
| Generated samples | Coherent short text | Repetition → temperature, attention |

Plot **learning curves** ([Chapter 11](../chapter-11-practical-methodology/README.md)): if val loss rises while train falls, reduce capacity or add dropout on non-recurrent connections.

---

## Common Mistakes

1. **Including pad tokens in loss** — deflates loss artificially; model ignores padding.
2. **Teacher forcing at inference** — impossible without oracle; use autoregressive decode.
3. **No gradient clipping on vanilla RNN** — NaN losses common.
4. **Shuffling without sorting by length** — wastes compute on extreme padding; sort-ish bucketing helps.
5. **Same truncate $k$ as dependency span** — copy tasks need $k$ ≥ span or use LSTM + attention.

---

## Connections

| Topic | Link |
|-------|------|
| Teacher forcing theory | Goodfellow §10.2.1; [Section 10.6](./section-06-encoder-decoder-sequence-models.md) |
| Gradient clipping | [Section 10.2](./section-02-vanishing-and-exploding-gradients.md) |
| LSTM/GRU cells | [Sections 10.3–10.4](./section-03-lstm-architecture.md) |
| Attention decoders | [Section 10.7](./section-07-attention-mechanism-preview.md) |
| Lab: character LM + seq2seq | [Lab 10](./section-lab-10-sequence-modeling-recurrent-and-recursive-nets.md) |
| Methodology | [Chapter 11](../chapter-11-practical-methodology/README.md) |

---

## Key Takeaways

1. Pad batches; mask loss and optionally use packed RNN for efficiency.
2. Teacher forcing trains autoregressive decoders with ground-truth prefixes — causes exposure bias.
3. Scheduled sampling and free-running segments mitigate train/test mismatch.
4. Truncated BPTT balances memory and gradient reach; pair with LSTM/GRU.
5. Gradient norm clipping is standard for recurrent training; choose $v$ via validation.

---

## Reflection Questions

1. Why does padding without masking produce misleadingly low loss?
2. How does scheduled sampling interpolate between teacher forcing and free running?
3. When is truncated BPTT harmful for learning?
4. What three special tokens does a seq2seq pipeline need at minimum?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 10.2.1, 10.11. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bengio, S., et al. (2015). Scheduled sampling for sequence prediction with recurrent neural networks. *NIPS*.
- Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
- Sutskever, I., et al. (2014). Sequence to sequence learning with neural networks. *NIPS*.

---

**Previous:** [Section 10.8 — Recursive Neural Networks](./section-08-recursive-neural-networks.md)  
**Next:** [Chapter 11 — Practical Methodology](../chapter-11-practical-methodology/README.md)



