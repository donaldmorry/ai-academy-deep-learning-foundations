# Section 10.4: GRU Architecture

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.10.2  
> **Prerequisites:** [Section 10.3](./section-03-lstm-architecture.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

The **Gated Recurrent Unit** ([GRU](../../GLOSSARY.md#gru)) simplifies [LSTM](../../GLOSSARY.md#lstm) gating by merging the forget and input gates into a single **update gate**, and using a **reset gate** to control how much past hidden state enters the candidate computation. Fewer parameters and gates often mean faster training with comparable quality on many tasks.

Goodfellow (§10.10.2) frames GRUs as answering: which LSTM pieces are necessary for dynamic time-scale control and selective forgetting?

---

## GRU Equations (Goodfellow, eq. 10.45–10.47)

**Hidden state update:**

$$
h_i^{(t)} = u_i^{(t)}\, h_i^{(t-1)} + \left(1 - u_i^{(t)}\right)\, \sigma\left(b_i + \sum_j U_{i,j}\, x_j^{(t)} + \sum_j W_{i,j}\, r_j^{(t)}\, h_j^{(t-1)}\right)
$$
> **Readable form:** New hidden = (update gate × old hidden) + (1 − update gate) × candidate. The candidate uses reset-gated previous hidden state.

**Update gate** $u$ ("how much to keep old state"):

$$
u_i^{(t)} = \sigma\left(b_{u,i} + \sum_j U_{u,i,j}\, x_j^{(t)} + \sum_j W_{u,i,j}\, h_j^{(t-1)}\right)
$$
> **Readable form:** Update gate = sigmoid of input and previous hidden — near 1 means copy forward; near 0 means replace with candidate.

**Reset gate** $r$ ("how much past to ignore when computing candidate"):

$$
r_i^{(t)} = \sigma\left(b_{r,i} + \sum_j U_{r,i,j}\, x_j^{(t)} + \sum_j W_{r,i,j}\, h_j^{(t-1)}\right)
$$
> **Readable form:** Reset gate = sigmoid controlling which dimensions of $\mathbf{h}^{(t-1)}$ feed into the new target state.

---

## Compact Vector Form

Concatenate $[\mathbf{h}^{(t-1)}; \mathbf{x}^{(t)}]$ as $\mathbf{z}^{(t)}$:

$$
\mathbf{r}^{(t)} = \sigma(W_r \mathbf{z}^{(t)} + \mathbf{b}_r)
$$
> **Readable form:** The reset gate chooses how much previous state should influence the candidate update.

$$
\mathbf{u}^{(t)} = \sigma(W_u \mathbf{z}^{(t)} + \mathbf{b}_u)
$$
> **Readable form:** The update gate chooses how much old hidden state to keep versus replace.

$$
\tilde{\mathbf{h}}^{(t)} = \tanh\left(W_h [\mathbf{r}^{(t)} \odot \mathbf{h}^{(t-1)}; \mathbf{x}^{(t)}] + \mathbf{b}_h\right)
$$

$$
\mathbf{h}^{(t)} = \mathbf{u}^{(t)} \odot \mathbf{h}^{(t-1)} + (1 - \mathbf{u}^{(t)}) \odot \tilde{\mathbf{h}}^{(t)}
$$
> **Readable form:** Reset masks old hidden; compute candidate; convex blend between old and new via update gate.

---

## GRU vs LSTM: Gate Correspondence

| LSTM | GRU analogue |
|------|--------------|
| Forget gate $\mathbf{f}^{(t)}$ | Combined into update gate $\mathbf{u}^{(t)}$ |
| Input gate $\mathbf{g}^{(t)}$ | $(1 - \mathbf{u}^{(t)})$ on candidate |
| Output gate $\mathbf{q}^{(t)}$ | No separate gate — $\mathbf{h}^{(t)}$ is the state |
| Cell state $\mathbf{s}^{(t)}$ | Merged with $\mathbf{h}^{(t)}$ |

**Key difference:** [LSTM](../../GLOSSARY.md#lstm) decouples memory ($\mathbf{s}$) from output ($\mathbf{h}$); [GRU](../../GLOSSARY.md#gru) uses one vector for both. LSTM can store without exposing; GRU always blends into $\mathbf{h}^{(t)}$.

---

## Behavioral Interpretation

**Update gate as conditional leaky integrator:**

- $u_i^{(t)} \to 1$: copy $h_i^{(t-1)}$ unchanged — "do nothing this step."
- $u_i^{(t)} \to 0$: replace with candidate — "write new content."

**Reset gate as selective history erasure:**

- $r_j^{(t)} \to 0$: dimension $j$ of past hidden state does not influence candidate — useful when starting a new phrase or entity.
- $r_j^{(t)} \to 1$: full history used in candidate computation.

Goodfellow notes reset introduces **additional nonlinearity** in the past→future relationship beyond linear leaky integration.

---

## Empirical Findings

Cho et al. (2014b), Chung et al. (2014, 2015), Jozefowicz et al. (2015), and Greff et al. (2015) compared architectural variants:

- No single variant clearly beats both LSTM and GRU on **all** tasks.
- **Forget gate** (LSTM) is the most critical LSTM ingredient.
- LSTM with forget-bias = 1 matches best explored variants.
- GRUs often train **faster** per epoch due to fewer parameters.

For production: try both; GRU for speed-sensitive pipelines, LSTM when marginal quality matters.

---

## Intuition: Dimmer Switch vs Two Switches

[LSTM](../../GLOSSARY.md#lstm) has separate switches for "erase notebook" (forget), "write new line" (input), and "read aloud" (output). [GRU](../../GLOSSARY.md#gru) combines erase+write into one **dimmer** (update gate) and adds a **reset** that decides whether to look at the notebook when drafting the next line.

Simpler wiring — sometimes sufficient, sometimes less expressive.

---

## NumPy: GRU Cell Step

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def gru_step(x_t, h_prev, params):
    """One GRU time step. W_* shape (hidden, hidden + input)."""
    W_r, W_u, W_h = params['W_r'], params['W_u'], params['W_h']
    b_r, b_u, b_h = params['b_r'], params['b_u'], params['b_h']

    z = np.concatenate([h_prev, x_t])
    r_t = sigmoid(W_r @ z + b_r)
    u_t = sigmoid(W_u @ z + b_u)

  # Reset gate applied to h_prev before candidate
    z_cand = np.concatenate([r_t * h_prev, x_t])
    h_tilde = np.tanh(W_h @ z_cand + b_h)

    h_t = u_t * h_prev + (1 - u_t) * h_tilde
    return h_t, {'r': r_t, 'u': u_t, 'h_tilde': h_tilde}

# Setup
input_dim, hidden_dim = 5, 6
np.random.seed(7)

def init_W():
    return 0.01 * np.random.randn(hidden_dim, hidden_dim + input_dim)

params = {f'W_{g}': init_W() for g in ['r', 'u', 'h']}
params.update({f'b_{g}': np.zeros(hidden_dim) for g in ['r', 'u', 'h']})

h = np.zeros(hidden_dim)
x = np.random.randn(input_dim)

states = []
for t in range(8):
    h, gates = gru_step(x, h, params)
    states.append(h.copy())

print("Final hidden norm:", np.linalg.norm(h).round(4))
print("Mean update gate (last step):", gates['u'].mean().round(3))
```

---

## NumPy: Parameter Count Comparison

```python
def count_params(rnn_type, input_dim, hidden_dim):
    if rnn_type == 'gru':
        # 3 gates × (W: hidden×(hidden+input) + b: hidden)
        return 3 * (hidden_dim * (hidden_dim + input_dim) + hidden_dim)
    elif rnn_type == 'lstm':
        # 4 gates (f, i, c, o)
        return 4 * (hidden_dim * (hidden_dim + input_dim) + hidden_dim)
    else:  # vanilla
        return hidden_dim * (hidden_dim + input_dim) + hidden_dim

for h in [128, 256, 512]:
    g = count_params('gru', 300, h)
    l = count_params('lstm', 300, h)
    print(f"hidden={h}: GRU={g:,}  LSTM={l:,}  ratio={l/g:.2f}x")
```

GRU has ~75% of LSTM gate parameters (3 vs 4 affine blocks).

---

## Worked Example: Update Gate at Topic Boundary

Sequence: `[INTRO] ... content ... [NEW_TOPIC] ...`

At `[NEW_TOPIC]`:

- **Reset gate** $\mathbf{r}^{(t)}$ may drop — candidate computed with less influence from intro hidden state.
- **Update gate** $\mathbf{u}^{(t)}$ may be low — hidden state shifts toward new candidate encoding the topic shift.

[LSTM](../../GLOSSARY.md#lstm) would instead lower forget gate and raise input gate on $\mathbf{s}^{(t)}$ while optionally keeping $\mathbf{h}^{(t)}$ stable via output gate — finer but costlier control.

---

## Common Mistakes

1. **Applying LSTM dropout patterns to GRU** — same principle (not on state blend path carelessly) but verify framework defaults.
2. **Assuming GRU is always faster *and* better** — task-dependent; measure perplexity/accuracy.
3. **Confusing reset and update** — reset affects candidate input; update affects old-vs-new blend.
4. **Using GRU for very long-range copy tasks without testing** — LSTM cell state can be more robust.
5. **Ignoring bidirectional variants** — GRU stacks work in [bidirectional RNNs](./section-05-bidirectional-rnns.md) identically to LSTM.

---

## Connections

| Topic | Link |
|-------|------|
| LSTM (full gating) | [Section 10.3](./section-03-lstm-architecture.md) |
| Vanishing gradients | [Section 10.2](./section-02-vanishing-and-exploding-gradients.md) |
| Encoder-decoder (Cho et al.) | [Section 10.6](./section-06-encoder-decoder-sequence-models.md) |
| Practical training | [Section 10.9](./section-09-practical-sequence-training.md) |
| Lab 10 comparison | [Lab 10](./section-lab-10-sequence-modeling-recurrent-and-recursive-nets.md) |

---

## Key Takeaways

1. GRU merges LSTM forget/input into one update gate; adds reset gate for candidate computation.
2. Single hidden vector $\mathbf{h}^{(t)}$ — no separate cell state.
3. Fewer parameters → often faster training; quality task-dependent.
4. Update gate implements conditional leaky integration; reset adds nonlinear history control.
5. Empirical studies find forget gate most critical in LSTM; no universal winner between LSTM and GRU.

---

## Reflection Questions

1. What capability might LSTM retain that GRU lacks by merging cell and hidden state?
2. When $u_i^{(t)} = 1$ for all $i$, what does the GRU reduce to?
3. How does the reset gate differ from the update gate functionally?
4. Why might GRU be preferred in resource-constrained deployment?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10.10.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*.
- Chung, J., et al. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. *NIPS Workshop*.
- Jozefowicz, R., et al. (2015). An empirical exploration of recurrent network architectures. *ICML*.

---

**Previous:** [Section 10.3 — LSTM Architecture](./section-03-lstm-architecture.md)  
**Next:** [Section 10.5 — Bidirectional RNNs](./section-05-bidirectional-rnns.md)


