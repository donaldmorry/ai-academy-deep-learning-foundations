# Section 10.2: Vanishing and Exploding Gradients

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.7, 10.11  
> **Prerequisites:** [Section 10.1](./section-01-unfolding-computational-graphs.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

[RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) apply the **same function** at every time step. Backpropagation through time (BPTT) multiplies Jacobians along the chain. Over many steps, gradients tend to **vanish** (shrink toward zero) or **explode** (grow without bound). This makes learning **long-term dependencies** — links between distant time steps — extraordinarily difficult for vanilla recurrent architectures.

Goodfellow (§10.7) states the core tension: to store memories robust to small perturbations, an [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) must enter parameter regions where gradients vanish. Long-term interaction gradients are then exponentially smaller than short-term ones.

---

## The Linear Recurrence Analogy

Consider a simplified recurrence without nonlinearity or inputs:

$$
\mathbf{h}^{(t)} = W^\top \mathbf{h}^{(t-1)}
$$
> **Readable form:** Hidden state = weight matrix transposed times previous hidden state.

Unrolling gives the **power method**:

$$
\mathbf{h}^{(t)} = (W^\top)^t \mathbf{h}^{(0)}
$$
> **Readable form:** State after $t$ steps = weight matrix raised to power $t$, times initial state.

With eigendecomposition $W = Q \Lambda Q^\top$:

$$
\mathbf{h}^{(t)} = Q^\top \Lambda^t Q \mathbf{h}^{(0)}
$$
> **Readable form:** Each eigenvalue $\lambda_i$ is raised to the $t$-th power — magnitudes $<1$ decay, $>1$ explode.

Any component of $\mathbf{h}^{(0)}$ not aligned with the dominant eigenvector is eventually discarded. The same eigenvalue logic governs gradient propagation backward through time.

---

## Scalar Intuition

For scalar weight $w$, the product $w^t$ vanishes if $|w| < 1$ and explodes if $|w| > 1$. In a **non-recurrent** deep net with different $w^{(t)}$ per layer, variance of the product scales differently — very deep feedforward nets can avoid the problem with careful scaling (Sussillo, 2014). **Recurrence reuses one $W$** — there is no per-step diversity to cancel bad eigenvalues.

---

## Nonlinear Composition

Real [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) compose $\tanh$ (or ReLU) at each step. Repeated composition yields highly nonlinear landscapes (Goodfellow, Fig. 10.15): most regions have tiny derivatives, some have large ones, with frequent alternation between increasing and decreasing behavior.

The BPTT gradient through $\mathbf{h}^{(t)}$ to $\mathbf{h}^{(1)}$ involves:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{h}^{(1)}} = \left(\prod_{t=2}^{T} \frac{\partial \mathbf{h}^{(t)}}{\partial \mathbf{h}^{(t-1)}}\right)^\top \frac{\partial \mathcal{L}}{\partial \mathbf{h}^{(T)}}
$$
> **Readable form:** Early-state gradient = product of all step Jacobians (transposed), times final-state gradient.

Each Jacobian includes $W^\top$ and the derivative of the activation (for tanh: $1 - h^2$, often small).

---

## Spectral Radius and Dynamical Systems

The **Jacobian** $J^{(t)} = \frac{\partial \mathbf{s}^{(t)}}{\partial \mathbf{s}^{(t-1)}}$ describes how small perturbations propagate. Its **spectral radius** (max absolute eigenvalue) determines long-term behavior:

| Spectral radius | Forward behavior | Backward behavior |
|-----------------|------------------|-------------------|
| $< 1$ | Contractive — past forgotten | Gradients shrink (vanish) |
| $> 1$ | Expanding | Gradients grow (explode) |
| $\approx 1$ | Edge of stability | Gradients can persist |

Echo state networks (§10.8) fix recurrent weights near this edge; [LSTMs](../../GLOSSARY.md#lstm) learn dynamic gating ([Section 10.3](./section-03-lstm-architecture.md)).

---

## Empirical Severity

Bengio et al. (1994) showed that as dependency span increases, SGD training of traditional [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) fails rapidly — success probability approaches **zero** for sequences of only length 10–20. This is not impossibility, but **practical unlearnability** within reasonable training budgets.

---

## Gradient Clipping (§10.11.1)

**Exploding gradients** cause parameter updates that overshoot into worse loss regions — cliffs in the loss landscape (Fig. 10.17) where the recurrent weight matrix is multiplied once per time step.

**Global norm clipping** (Pascanu et al., 2013) rescales the full gradient vector when its norm exceeds threshold $v$:

$$
\mathbf{g} \leftarrow \begin{cases} \mathbf{g} & \text{if } \|\mathbf{g}\| \leq v \\ \dfrac{v}{\|\mathbf{g}\|}\mathbf{g} & \text{otherwise} \end{cases}
$$
> **Readable form:** If gradient norm exceeds $v$, scale it down to norm $v$ while keeping direction.

**Properties:**

- Preserves gradient **direction** (unlike element-wise clipping).
- Bounds step size on steep cliffs.
- Does **not** fix vanishing gradients — only explosions.
- Introduces a heuristic bias (not unbiased SGD) that works empirically.

**Element-wise clipping** caps each component separately; direction may change. Both variants are widely used. Typical [hyperparameter](../../GLOSSARY.md#hyperparameter): $v \in \{1, 5, 10\}$.

---

## Regularizing Information Flow (§10.11.2)

Pascanu et al. (2013) propose encouraging backpropagated gradients $\nabla_{\mathbf{h}^{(t)}} \mathcal{L}$ to maintain magnitude when flowing to $\mathbf{h}^{(t-1)}$:

$$
\Omega = \sum_t \left(\frac{\left\| (\nabla_{\mathbf{h}^{(t)}} \mathcal{L})^\top \frac{\partial \mathbf{h}^{(t)}}{\partial \mathbf{h}^{(t-1)}} \right\|}{\|\nabla_{\mathbf{h}^{(t)}} \mathcal{L}\|} - 1\right)^2
$$
> **Readable form:** Penalty when the ratio of backpropagated gradient magnitude to incoming gradient deviates from 1.

Combined with norm clipping, this can extend learnable dependency span. On abundant-data tasks (language modeling), [LSTMs](../../GLOSSARY.md#lstm) remain more effective.

---

## Architectural Mitigations (Preview)

| Strategy | Mechanism | Section |
|----------|-----------|--------|
| [LSTM](../../GLOSSARY.md#lstm) / [GRU](../../GLOSSARY.md#gru) | Gated self-loops; gradient highways | 10.3, 10.4 |
| Skip connections through time | Short paths with delay $d$ | §10.9.1 |
| Leaky units | Linear self-loop $\alpha \approx 1$ | §10.9.2 |
| Gradient clipping | Cap exploding norms | This section |
| Attention | Direct access to all encoder states | [Section 10.7](./section-07-attention-mechanism-preview.md) |

Goodfellow's theme (§10.11): designing **easy-to-optimize models** (LSTM + SGD) often beats exotic optimizers on vanilla RNNs.

---

## Intuition: Telephone Game vs Written Notes

Vanishing gradients are like a **telephone game** — each person (time step) slightly garbles the message; after 50 steps, the original signal is noise. Short-term gradients (neighbor steps) still carry clear signal; long-term gradients drown in rounding.

Exploding gradients are the opposite — one whisper becomes a shout. Clipping is like a volume limiter on the feedback channel.

[LSTMs](../../GLOSSARY.md#lstm) add a **written note** (cell state) that can be copied forward with near-unit gain when the forget gate allows it.

---

## NumPy: Gradient Norm Clipping

```python
import numpy as np

def clip_grad_norm(grads, max_norm):
    """Clip list of gradient arrays by global L2 norm."""
    total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-8)
        return [g * scale for g in grads], total_norm, scale
    return grads, total_norm, 1.0

# Simulate exploding gradient from long BPTT
np.random.seed(0)
T = 50
hidden = 8
W = 1.05 * np.eye(hidden)  # spectral radius > 1 → explosion

grad_h = np.random.randn(hidden) * 0.01
norms = []
for t in range(T):
    grad_h = W.T @ grad_h
    norms.append(np.linalg.norm(grad_h))

print(f"Gradient norm at t=0:  {norms[0]:.4f}")
print(f"Gradient norm at t=49: {norms[-1]:.2e}")  # exploded

# Clip as if this were the parameter gradient vector
g = [grad_h]
clipped, raw_norm, scale = clip_grad_norm(g, max_norm=5.0)
print(f"Raw norm: {raw_norm:.2e}, scale: {scale:.4f}, clipped: {np.linalg.norm(clipped[0]):.4f}")
```

---

## NumPy: Vanishing Through tanh

```python
def jacobian_chain_norm(W, h_seq):
    """Product of ||W^T diag(1-h^2)||_2 along a trajectory."""
    prod = 1.0
    for h in h_seq[1:]:
        dh = 1 - h ** 2          # tanh derivative (element-wise)
        J_norm = np.linalg.norm(W.T @ np.diag(dh), 2)
        prod *= J_norm
    return prod

W = 0.5 * np.random.randn(4, 4)
h_seq = [np.tanh(0.3 * np.ones(4)) for _ in range(20)]
print("Jacobian product norm (20 steps):", jacobian_chain_norm(W, h_seq))
# Typically << 1 → vanishing
```

---

## Worked Example: Dependency Span 15

Suppose a synthetic task requires copying a bit from $t=1$ to $t=15$. With $|w| = 0.9$ in a linearized model:

$$
w^{14} \approx 0.23
$$
> **Readable form:** Signal from step 1 retains only ~23% amplitude at step 15.

With $|w| = 1.1$: $1.1^{14} \approx 3.8$ — gradient explodes. Real networks with $\tanh$ saturate further, often making effective decay faster than $|w|^t$.

---

## Common Mistakes

1. **Using clipping alone for long dependencies** — stops explosions but not vanishing.
2. **Threshold $v$ too small** — underfits; gradients never move meaningfully.
3. **Threshold $v$ too large** — clipping never activates; NaN/Inf from explosion.
4. **Initializing $W$ with large eigenvalues** — Sutskever et al. (2013) use spectral radius ~1.2 with orthogonal init for LSTM.
5. **Ignoring activation saturation** — tanh in linear region with $|W| > 1$ can still explode in backprop.

---

## Connections

| Topic | Link |
|-------|------|
| Unfolding and BPTT | [Section 10.1](./section-01-unfolding-computational-graphs.md) |
| LSTM gating solution | [Section 10.3](./section-03-lstm-architecture.md) |
| Optimization cliffs | [Chapter 08 — Optimization](../chapter-08-optimization/README.md) |
| Practical training | [Section 10.9](./section-09-practical-sequence-training.md) |
| Transformers (no recurrence) | [Course 2, Chapter 24](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-24-deep-learning-nlp/README.md) |

---

## Key Takeaways

1. BPTT multiplies Jacobians across time — eigenvalues $<1$ vanish, $>1$ explode.
2. Vanishing gradients hide long-term dependency signal in short-term noise.
3. Gradient norm clipping fixes explosions by bounding update magnitude; direction preserved.
4. Information-flow regularization and gated architectures address vanishing more directly.
5. LSTM + SGD largely replaced second-order methods for sequence training in practice.

---

## Reflection Questions

1. Why does parameter sharing in RNNs make vanishing gradients worse than in deep feedforward nets?
2. If gradients vanish, can the model still learn short-range patterns? Give an example.
3. Why does gradient clipping not help with vanishing gradients?
4. What does spectral radius $\approx 1$ imply for memory vs trainability?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 10.7, 10.11. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE TNN*.
- Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
- Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen*. Diploma thesis, TUM.

---

**Previous:** [Section 10.1 — Unfolding Computational Graphs](./section-01-unfolding-computational-graphs.md)  
**Next:** [Section 10.3 — LSTM Architecture](./section-03-lstm-architecture.md)



