# Section 10.1: Unfolding Computational Graphs

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.1–10.2  
> **Prerequisites:** [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md); [Chapter 09 — Convolutional Networks](../chapter-09-convolutional-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

A **computational graph** formalizes how inputs, parameters, and intermediate values flow into outputs and loss ([Chapter 06](../chapter-06-deep-feedforward-networks/README.md)). For sequences, the same transition function is applied repeatedly — once per time step. **Unfolding** replaces the compact recurrent circuit with an explicit chain of nodes, one per time step, revealing how [parameter sharing](../../GLOSSARY.md#recurrent-neural-network-rnn) works across variable-length inputs.

Goodfellow begins with a dynamical system:

$$
\mathbf{s}^{(t)} = f(\mathbf{s}^{(t-1)}; \boldsymbol{\theta})
$$
> **Readable form:** Current state equals the same function $f$ applied to the previous state, using shared parameters $\boldsymbol{\theta}$.

For $\tau$ time steps, unfolding applies this definition $\tau - 1$ times until recurrence disappears from the expression. The result is a directed acyclic graph (DAG) suitable for standard [backpropagation](../../GLOSSARY.md#backpropagation).

With external inputs, the hidden state update becomes:

$$
\mathbf{h}^{(t)} = f(\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}; \boldsymbol{\theta})
$$
> **Readable form:** Hidden state at time $t$ depends on the previous hidden state and the current input, through one shared function $f$.

The unfolded graph makes two information flows visible: **forward in time** (predictions and loss) and **backward in time** (gradients via BPTT).

---

## Why Parameter Sharing Matters

Without sharing, you would need a separate model $g^{(t)}$ for every position and sequence length:

$$
\mathbf{h}^{(t)} = g^{(t)}(\mathbf{x}^{(t)}, \mathbf{x}^{(t-1)}, \ldots, \mathbf{x}^{(1)})
$$
> **Readable form:** Each time step could have its own mapping from the entire past — impractical and data-hungry.

Unfolding factorizes $g^{(t)}$ into repeated application of $f$:

$$
\mathbf{h}^{(t)} = f(\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}; \boldsymbol{\theta})
$$
> **Readable form:** One learned transition rule, reused at every step — the defining property of an [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn).

**Benefits (Goodfellow, §10.1):**

1. Model input size is fixed regardless of sequence length (state-to-state transition, not variable-length history).
2. The same $\boldsymbol{\theta}$ applies at every time step — generalization to unseen lengths and statistical strength across positions.

**Parameter sharing assumption:** the conditional distribution $P(\mathbf{h}^{(t+1)} \mid \mathbf{h}^{(t)})$ is **stationary** — the transition rule does not depend on absolute time index $t$.

---

## Standard RNN Forward Propagation

Figure 10.3 in Goodfellow defines the canonical sequence-to-sequence [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) with tanh hidden units:

$$
\mathbf{a}^{(t)} = \mathbf{b} + W\mathbf{h}^{(t-1)} + U\mathbf{x}^{(t)}
$$
> **Readable form:** Pre-activation = bias + recurrent contribution + input contribution.

$$
\mathbf{h}^{(t)} = \tanh(\mathbf{a}^{(t)})
$$
> **Readable form:** Hidden state = element-wise hyperbolic tangent of pre-activation.

$$
\mathbf{o}^{(t)} = \mathbf{c} + V\mathbf{h}^{(t)}, \quad \hat{\mathbf{y}}^{(t)} = \mathrm{softmax}(\mathbf{o}^{(t)})
$$
> **Readable form:** Logits from hidden state, then softmax for discrete outputs (e.g., next word).

**Weight matrices:**

| Symbol | Connection | Role |
|--------|------------|------|
| $U$ | input → hidden | Encodes current observation |
| $W$ | hidden → hidden | Carries memory forward |
| $V$ | hidden → output | Produces predictions |

**Total sequence loss** (negative log-likelihood summed over time):

$$
\mathcal{L} = \sum_{t=1}^{\tau} \mathcal{L}^{(t)} = -\sum_{t=1}^{\tau} \log p_{\text{model}}\big(y^{(t)} \mid \mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(t)}\big)
$$
> **Readable form:** Total loss = sum of per-step prediction errors across the sequence.

---

## Unfolded Graph vs Circuit Diagram

Goodfellow presents two equivalent views:

| View | Advantage |
|------|-----------|
| **Circuit** (one node per physical unit) | Compact; shows real-time recurrence with delay |
| **Unfolded graph** (one node per time step) | Explicit computation order; shows BPTT paths |

The black square in circuit diagrams denotes a **one-step delay**: state at $t$ influences state at $t+1$.

When trained to predict the future from the past, $\mathbf{h}^{(t)}$ becomes a **lossy summary** of task-relevant history — necessarily compressing an arbitrary-length input into a fixed-size vector.

---

## Backpropagation Through Time (BPTT)

BPTT applies generalized backpropagation to the unfolded graph. Runtime is $O(\tau)$ — inherently sequential in the forward pass. Memory is also $O(\tau)$ because intermediate states must be stored for the backward pass.

**Truncated BPTT:** for very long sequences, backpropagate only through the last $k$ time steps instead of the full $\tau$. This trades gradient fidelity for memory and speed — a standard practical choice when $\tau$ is thousands of steps.

Gradient at hidden step $t$ combines contributions from the output at $t$ and from step $t+1$:

$$
\nabla_{\mathbf{h}^{(t)}} \mathcal{L} = W^\top \big(\nabla_{\mathbf{h}^{(t+1)}} \mathcal{L} \odot (1 - (\mathbf{h}^{(t+1)})^2)\big) + V^\top \nabla_{\mathbf{o}^{(t)}} \mathcal{L}
$$
> **Readable form:** Hidden gradient = recurrent backprop through $W$ (scaled by tanh derivative) plus output backprop through $V$.

The product of Jacobians $\prod_t \frac{\partial \mathbf{h}^{(t)}}{\partial \mathbf{h}^{(t-1)}}$ across many steps causes [vanishing and exploding gradients](../../GLOSSARY.md#vanishing-gradient) — covered in [Section 10.2](./section-02-vanishing-and-exploding-gradients.md).

---

## Intuition: Year Extraction

Goodfellow's motivating example: in both "I went to Nepal in **2009**" and "In **2009**, I went to Nepal," the year must be recognized regardless of position. A feedforward net with fixed length needs separate rules per position. An unfolded [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) reuses the same $f$ at every word, learning position-invariant patterns.

Similarly, 1-D convolutions ([TDNNs](https://www.deeplearningbook.org/)) share parameters across time but are **shallow** — each output depends only on a small neighborhood. RNN outputs depend on the **entire** previous chain through recurrence.

---

## NumPy: Unfold and Forward Pass

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def rnn_forward(x_seq, U, W, V, b, c, h0=None):
    """
    Vanilla RNN forward pass — explicit unfolding.
    x_seq: list of input vectors, one per time step.
  U: (hidden, input), W: (hidden, hidden), V: (output, hidden)
    """
    h_prev = np.zeros(W.shape[0]) if h0 is None else h0.copy()
    states, outputs, losses = [], [], []

    for t, x_t in enumerate(x_seq):
        a_t = b + W @ h_prev + U @ x_t
        h_t = np.tanh(a_t)
        o_t = c + V @ h_t
        y_hat = softmax(o_t)
        states.append(h_t)
        outputs.append(y_hat)
        h_prev = h_t

    return np.stack(states), np.stack(outputs)

# Tiny character vocabulary: a=0, b=1, c=2
Vocab = 3
hidden = 4
U = 0.01 * np.random.randn(hidden, Vocab)
W = 0.01 * np.random.randn(hidden, hidden)
V = 0.01 * np.random.randn(Vocab, hidden)
b = np.zeros(hidden)
c = np.zeros(Vocab)

# One-hot inputs for sequence "abc"
seq = [np.eye(Vocab)[i] for i in [0, 1, 2]]
H, Y_hat = rnn_forward(seq, U, W, V, b, c)
print("Hidden states shape:", H.shape)   # (3, 4) — 3 unfolded time steps
print("Output probs at t=2:", Y_hat[2].round(3))
```

Each loop iteration is one **unfolded layer** sharing $(U, W, V, b, c)$.

---

## Worked Example: Unfolding $\tau = 3$

Given $\mathbf{h}^{(t)} = \tanh(W\mathbf{h}^{(t-1)} + U\mathbf{x}^{(t)})$ with $\mathbf{h}^{(0)} = \mathbf{0}$:

| Step | Computation | Graph depth |
|------|-------------|-------------|
| $t=1$ | $\mathbf{h}^{(1)} = \tanh(U\mathbf{x}^{(1)})$ | 1 application of $f$ |
| $t=2$ | $\mathbf{h}^{(2)} = \tanh(W\mathbf{h}^{(1)} + U\mathbf{x}^{(2)})$ | 2 applications |
| $t=3$ | $\mathbf{h}^{(3)} = \tanh(W\mathbf{h}^{(2)} + U\mathbf{x}^{(3)})$ | 3 applications |

The unfolded graph has $3$ copies of the transition block — same weights, different time-indexed activations. BPTT backpropagates from $\mathcal{L}^{(3)}$ through all three blocks.

---

## RNN Design Patterns (Goodfellow, §10.2)

| Pattern | Recurrence | Use case |
|---------|------------|----------|
| Hidden-to-hidden (Fig. 10.3) | $W$ connects $\mathbf{h}^{(t-1)} \to \mathbf{h}^{(t)}$ | Most powerful; full memory |
| Output-to-hidden (Fig. 10.4) | Only $\mathbf{o}^{(t-1)} \to \mathbf{h}^{(t)}$ | Easier parallel training; weaker |
| Encoder summary (Fig. 10.5) | Read sequence, one output at end | Classification / embedding |

The hidden-to-hidden design is **Turing-complete** (finite size) but expensive to train. Output-recurrence models can train steps in parallel when targets are provided ([teacher forcing](../../GLOSSARY.md#teacher-forcing) — [Section 10.9](./section-09-practical-sequence-training.md)).

---

## Common Mistakes

1. **Confusing unfold with unroll during inference** — unfolding is a graph view; generation still runs one step at a time.
2. **Different weights per time step** — breaks parameter sharing; use the same $W, U, V$ everywhere.
3. **Ignoring $\mathbf{h}^{(0)}$ initialization** — often $\mathbf{0}$ or a learned vector; must be consistent train/test.
4. **Expecting full BPTT on million-token sequences** — use truncated BPTT or gated architectures.
5. **Treating time index as literal clock time** — $t$ is usually position in the sequence, not wall-clock seconds.

---

## Connections

| Topic | Link |
|-------|------|
| Computational graphs | [Chapter 06 — Deep Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md) |
| 1-D convolutions on sequences | [Chapter 09 — Convolutional Networks](../chapter-09-convolutional-networks/README.md) |
| Vanishing gradients | [Section 10.2](./section-02-vanishing-and-exploding-gradients.md) |
| LSTM / GRU gating | [Sections 10.3–10.4](./section-03-lstm-architecture.md) |
| Encoder-decoder | [Section 10.6](./section-06-encoder-decoder-sequence-models.md) |

---

## Key Takeaways

1. Unfolding turns recurrence into a deep DAG with shared parameters across time steps.
2. Parameter sharing enables generalization to unseen sequence lengths with $O(1)$ parameters in $\tau$.
3. Standard RNN forward prop: affine → tanh → output; loss summed over time steps.
4. BPTT is backprop on the unfolded graph — $O(\tau)$ time and memory; truncation is standard for long sequences.
5. Hidden state $\mathbf{h}^{(t)}$ is a lossy, learned summary of past inputs relevant to the task.

---

## Reflection Questions

1. Why does parameter sharing help when the same fact (e.g., a year) can appear at different positions?
2. What is lost when you truncate BPTT to the last $k$ steps?
3. How does an unfolded RNN differ from a deep feedforward network with the same number of layers?
4. When would output-recurrence (Fig. 10.4) be preferable to hidden-to-hidden recurrence?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10.1–10.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*.
- Graves, A. (2012). *Supervised Sequence Labelling with Recurrent Neural Networks*. Springer.

---

**Previous:** [Chapter 09 — Convolutional Networks](../chapter-09-convolutional-networks/README.md)  
**Next:** [Section 10.2 — Vanishing and Exploding Gradients](./section-02-vanishing-and-exploding-gradients.md)



