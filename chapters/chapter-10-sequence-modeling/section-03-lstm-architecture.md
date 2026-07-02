# Section 10.3: LSTM Architecture

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.10.1  
> **Prerequisites:** [Section 10.2](./section-02-vanishing-and-exploding-gradients.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

The **Long Short-Term Memory** ([LSTM](../../GLOSSARY.md#lstm)) network (Hochreiter & Schmidhuber, 1997) addresses [vanishing gradients](../../GLOSSARY.md#vanishing-gradient) by creating paths through time where derivatives neither vanish nor explode. Its central mechanism is a **cell state** $\mathbf{s}^{(t)}$ with a **gated linear self-loop** — the forget gate dynamically controls how much past information to retain.

Unlike leaky units (§10.9.2) with fixed $\alpha \approx 1$, [LSTM](../../GLOSSARY.md#lstm) gates are **context-dependent**: even with fixed parameters, integration time scales change based on the input sequence.

---

## LSTM Cell Components

Each **LSTM cell** replaces a simple recurrent hidden unit with:

| Component | Symbol | Role |
|-----------|--------|------|
| **Cell state** | $\mathbf{s}^{(t)}$ | Memory highway; linear self-loop |
| **Forget gate** | $\mathbf{f}^{(t)}$ | How much past cell state to keep |
| **Input gate** | $\mathbf{g}^{(t)}$ | How much new candidate to write |
| **Output gate** | $\mathbf{q}^{(t)}$ | How much cell state to expose as $\mathbf{h}^{(t)}$ |
| **Candidate** | $\tilde{\mathbf{c}}^{(t)}$ | Proposed new content (tanh) |

All gates use **sigmoid** $\sigma(\cdot) \in (0, 1)$ — soft binary switches. The cell update is **additive**, enabling gradient flow similar to ResNet skip connections.

---

## Forward Propagation Equations

**Forget gate** (controls self-loop weight):

$$
f_i^{(t)} = \sigma\left(b_{f,i} + \sum_j U_{f,i,j}\, x_j^{(t)} + \sum_j W_{f,i,j}\, h_j^{(t-1)}\right)
$$
> **Readable form:** Forget gate for cell $i$ = sigmoid of affine combo of current input and previous hidden state.

**Cell state update:**

$$
s_i^{(t)} = f_i^{(t)}\, s_i^{(t-1)} + g_i^{(t)}\, \sigma\left(b_i + \sum_j U_{i,j}\, x_j^{(t)} + \sum_j W_{i,j}\, h_j^{(t-1)}\right)
$$
> **Readable form:** New cell state = (forget × old state) + (input gate × new candidate). Note: Goodfellow uses $\sigma$ for the candidate nonlinearity in eq. 10.41; implementations often use $\tanh$ for the candidate.

**Input gate:**

$$
g_i^{(t)} = \sigma\left(b_{g,i} + \sum_j U_{g,i,j}\, x_j^{(t)} + \sum_j W_{g,i,j}\, h_j^{(t-1)}\right)
$$
> **Readable form:** Input gate = sigmoid controlling how much candidate content enters the cell.

**Hidden output:**

$$
h_i^{(t)} = \tanh(s_i^{(t)})\, q_i^{(t)}
$$
> **Readable form:** Hidden unit = tanh of cell state, scaled by output gate.

**Output gate:**

$$
q_i^{(t)} = \sigma\left(b_{o,i} + \sum_j U_{o,i,j}\, x_j^{(t)} + \sum_j W_{o,i,j}\, h_j^{(t-1)}\right)
$$
> **Readable form:** Output gate = sigmoid controlling visibility of cell state to downstream layers.

Vector form (modern notation, concatenating $[\mathbf{h}^{(t-1)}; \mathbf{x}^{(t)}]$):

$$
\mathbf{f}^{(t)} = \sigma(W_f [\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}] + \mathbf{b}_f)
$$
> **Readable form:** The forget gate outputs values between 0 and 1 that decide how much old cell state to keep.

$$
\tilde{\mathbf{c}}^{(t)} = \tanh(W_c [\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}] + \mathbf{b}_c)
$$
> **Readable form:** The candidate cell update proposes new memory content from the previous hidden state and current input.

$$
\mathbf{s}^{(t)} = \mathbf{f}^{(t)} \odot \mathbf{s}^{(t-1)} + \mathbf{g}^{(t)} \odot \tilde{\mathbf{c}}^{(t)}
$$

$$
\mathbf{h}^{(t)} = \mathbf{q}^{(t)} \odot \tanh(\mathbf{s}^{(t)})
$$
> **Readable form:** Forget old memory element-wise; add gated new content; output gated tanh of cell.

---

## Peephole Connections

Goodfellow notes a variant where the **cell state** $\mathbf{s}^{(t)}$ feeds into the three gates as an extra input (Gers et al., 2000). This adds three weight connections per unit but lets gates "peek" at memory when deciding read/write behavior.

**Forget-gate bias trick:** initializing forget-gate bias to **1** (Gers et al., 2000; Jozefowicz et al., 2015) makes LSTMs default to retaining memory — often improves performance.

---

## Why LSTMs Beat Vanilla RNNs

1. **Gradient highway:** when $\mathbf{f}^{(t)} \approx 1$, gradient flows through $\mathbf{s}^{(t)}$ with near-unit gain across many steps.
2. **Selective forgetting:** $\mathbf{f}^{(t)} \approx 0$ clears irrelevant state (e.g., between sub-sequences).
3. **Separate memory and output:** cell state can store information without immediately exposing it via $\mathbf{h}^{(t)}$.
4. **Dynamic time constants:** gates adapt per time step and input.

Empirically successful on handwriting (Graves et al., 2009), speech (Graves et al., 2013), machine translation (Sutskever et al., 2014), and image captioning (Vinyals et al., 2014).

---

## Intuition: Gated Notebook

Imagine taking notes during a lecture:

- **Forget gate:** erase irrelevant earlier bullets when the topic changes.
- **Input gate:** decide how much of the new sentence to write down.
- **Cell state:** the notebook itself — can accumulate over an hour.
- **Output gate:** decide what sentence to speak aloud vs keep internal.

A vanilla [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) must compress everything into one small sticky note ($\mathbf{h}^{(t)}$) rewritten every second.

---

## NumPy: LSTM Cell Step

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def lstm_step(x_t, h_prev, c_prev, params):
    """
    One LSTM time step.
    params: dict with W_f, W_i, W_c, W_o, b_f, b_i, b_c, b_o
    W_* shape (hidden, hidden + input)
    """
    W_f, W_i, W_c, W_o = params['W_f'], params['W_i'], params['W_c'], params['W_o']
    b_f, b_i, b_c, b_o = params['b_f'], params['b_i'], params['b_c'], params['b_o']

    concat = np.concatenate([h_prev, x_t])

    f_t = sigmoid(W_f @ concat + b_f)       # forget gate
    i_t = sigmoid(W_i @ concat + b_i)       # input gate
    c_tilde = np.tanh(W_c @ concat + b_c)   # candidate
    o_t = sigmoid(W_o @ concat + b_o)       # output gate

    c_t = f_t * c_prev + i_t * c_tilde      # cell state
    h_t = o_t * np.tanh(c_t)                # hidden output

    return h_t, c_t, {'f': f_t, 'i': i_t, 'o': o_t}

# Dimensions
input_dim, hidden_dim = 3, 4
np.random.seed(42)

def init_W():
    return 0.01 * np.random.randn(hidden_dim, hidden_dim + input_dim)

params = {k: init_W() for k in ['W_f', 'W_i', 'W_c', 'W_o']}
params.update({k: np.zeros(hidden_dim) for k in ['b_f', 'b_i', 'b_c', 'b_o']})
params['b_f'] = np.ones(hidden_dim)  # forget bias = 1 (Gers et al.)

h = np.zeros(hidden_dim)
c = np.zeros(hidden_dim)
x = np.random.randn(input_dim)

for step in range(5):
    h, c, gates = lstm_step(x, h, c, params)
    print(f"step {step}: ||h||={np.linalg.norm(h):.3f}, mean forget={gates['f'].mean():.3f}")
```

---

## Worked Example: Copy Task at $t=50$

In the "copy flag" benchmark (Hochreiter & Schmidhuber, 1997), a marker at $t=1$ must be reproduced at $t=50$. Vanilla [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) fail; [LSTM](../../GLOSSARY.md#lstm) learns to set $\mathbf{f}^{(t)} \approx 1$ from $t=1$ to $t=49$, preserving cell content, then open $\mathbf{q}^{(t)}$ at $t=50$ to emit the stored value.

Gradient through the cell path:

$$
\frac{\partial s_i^{(t)}}{\partial s_i^{(t-1)}} = f_i^{(t)}
$$
> **Readable form:** Cell gradient multiplier = forget gate value. If $f \approx 1$ for 49 steps, gradient survives.

---

## LSTM vs Alternatives

| Model | Gates | Parameters | Notes |
|-------|-------|------------|-------|
| Vanilla RNN | 0 | Fewest | Vanishing gradients |
| Leaky unit | 0 (fixed $\alpha$) | Few | Fixed time constant |
| [LSTM](../../GLOSSARY.md#lstm) | 3 (f, i, o) | Most | Best long-range; default for years |
| [GRU](../../GLOSSARY.md#gru) | 2 (update, reset) | Fewer | Often comparable speed/quality |

Greff et al. (2015) ablated LSTM variants — **forget gate** was the most critical component.

---

## Common Mistakes

1. **Confusing $\mathbf{h}^{(t)}$ and $\mathbf{s}^{(t)}$** — cell state is memory; hidden is gated output.
2. **Zero forget-gate bias** — model starts by discarding memory; harder to train.
3. **Applying dropout to cell state** — destroys memory; dropout on hidden/recurrent connections instead.
4. **Expecting LSTM to fix all long-range tasks** — very long sequences still benefit from attention ([Section 10.7](./section-07-attention-mechanism-preview.md)).
5. **Not using truncated BPTT** on long sequences — LSTM helps gradients but memory is still $O(\tau)$.

---

## Connections

| Topic | Link |
|-------|------|
| Vanishing gradients | [Section 10.2](./section-02-vanishing-and-exploding-gradients.md) |
| GRU (simpler gating) | [Section 10.4](./section-04-gru-architecture.md) |
| Encoder-decoder | [Section 10.6](./section-06-encoder-decoder-sequence-models.md) |
| Lab: character LM | [Lab 10](./section-lab-10-sequence-modeling-recurrent-and-recursive-nets.md) |
| Explicit memory / NTM | [Section 10.7](./section-07-attention-mechanism-preview.md) |

---

## Key Takeaways

1. LSTM cell state provides a linear self-loop with gated, context-dependent retention.
2. Forget, input, and output gates control erase, write, and read operations.
3. Additive cell updates create gradient paths that bypass repeated Jacobian products.
4. Forget-gate bias initialization to 1 is a well-supported training trick.
5. LSTMs remain a strong baseline; GRUs trade parameters for similar behavior.

---

## Reflection Questions

1. Which gate would you expect to activate when the topic of a paragraph changes?
2. Why is the cell update additive rather than multiplicative like $\mathbf{h}^{(t)} = \tanh(W\mathbf{h}^{(t-1)} + \cdots)$?
3. How does peephole connectivity change what the forget gate can sense?
4. When might a [GRU](../../GLOSSARY.md#gru) be preferred over LSTM?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10.10.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*.
- Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation*.
- Greff, K., et al. (2017). LSTM: A search space odyssey. *IEEE TNNLS*.

---

**Previous:** [Section 10.2 — Vanishing and Exploding Gradients](./section-02-vanishing-and-exploding-gradients.md)  
**Next:** [Section 10.4 — GRU Architecture](./section-04-gru-architecture.md)
