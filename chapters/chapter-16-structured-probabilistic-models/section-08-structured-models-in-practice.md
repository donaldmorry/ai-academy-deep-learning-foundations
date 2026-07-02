# Section 16.8: Structured Models in Practice

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.8  
> **Prerequisites:** [Section 16.7](./section-07-deep-learning-as-graphical-models.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## From Textbook Graphs to Speech, Text, and Vision Pipelines

Chapter 16 closes by connecting **structured probabilistic models** to workhorse applications: **Hidden Markov Models (HMMs)**, **Conditional Random Fields (CRFs)**, and **neural structured prediction**. These models combine graphical factorization with domain structure - sequences, grids, parse trees - and remain relevant even as transformers dominate, because they clarify **what** is being optimized and **which** independence assumptions hold.

Analogy: HMMs and CRFs are the sheet music of sequential prediction - transformers are a full orchestra. You still read the score to know which notes depend on which bars.

Lab 16 ([lab-16.md](./section-lab-16-structured-probabilistic-models.md)) asks you to implement sampling and exact inference on a small BN; this section surveys production-scale structured templates.

---

## Hidden Markov Models

**HMM** - chain BN over latent states $s_t$ with observations $o_t$:

$$
p(s_{1:T}, o_{1:T}) = p(s_1) \prod_{t=2}^{T} p(s_t \mid s_{t-1}) \prod_{t=1}^{T} p(o_t \mid s_t)
$$
> **Readable form:** Initial state, Markov transitions on hidden chain, each observation depends only on current state - memoryless given $s_t$.

| Task | Algorithm | Complexity |
|------|-----------|------------|
| Likelihood $p(o_{1:T})$ | Forward | $O(T S^2)$ |
| Posterior $p(s_t \mid o)$ | Forward-backward | $O(T S^2)$ |
| Most likely path | Viterbi (MAP) | $O(T S^2)$ |

Speech recognition historically used Gaussian-mixture HMMs; modern **hybrid** and **end-to-end** systems replace explicit HMM with CTC or attention ([Chapter 12](../chapter-12-applications/README.md)), but HMM math underpins **dynamic programming** in many decoders.

```python
import numpy as np

def viterbi(log_emission, log_trans, log_pi):
    """log_emission[t,s], log_trans[s,s'], log_pi[s] - MAP state path."""
    T, S = log_emission.shape
    dp = np.full((T, S), -np.inf)
    bp = np.zeros((T, S), dtype=int)
    dp[0] = log_pi + log_emission[0]
    for t in range(1, T):
        for s in range(S):
            scores = dp[t-1] + log_trans[:, s]
            bp[t, s] = np.argmax(scores)
            dp[t, s] = scores[bp[t, s]] + log_emission[t, s]
    path = [np.argmax(dp[-1])]
    for t in range(T-1, 0, -1):
        path.append(bp[t, path[-1]])
    return path[::-1]
```

---

## Linear-Chain Conditional Random Fields

**CRF** - **discriminative** undirected model over label sequence $y$ given features $x$:

$$
p(y \mid x) = \frac{1}{Z(x)} \exp\left(\sum_t \psi_t(y_t, x) + \sum_t \psi_{t,t+1}(y_t, y_{t+1}, x)\right)
$$
> **Readable form:** Score sequence y by unary potentials at each position plus pairwise transitions - normalized over all label sequences by Z(x).

Unlike HMM **generative** $p(o,s)$, CRF models $p(y \mid x)$ directly - no observation model independence assumptions.

**Viterbi** on chain CRF finds MAP label sequence - same DP skeleton as HMM Viterbi with emission replaced by unary scores.

| Model | Type | Models |
|-------|------|--------|
| HMM | Generative | $p(o, s)$ |
| MEMM | Discriminative directed | $p(s_t \mid s_{t-1}, o)$ |
| CRF | Discriminative undirected | $p(y \mid x)$ |

---

## Neural CRF and Structured Prediction Preview

Replace hand-crafted $\psi$ with **neural network emissions**:

$$
\psi_t(y_t, x) = (W y_t)^\top \mathrm{CNN}(x)_t
$$
> **Readable form:** Unary score equals dot product of label embedding and neural feature at position t - "neural CRF" in modern NLP/vision parsing.

**Structured SVM / max-margin** trains to score correct structure above incorrect - complements probabilistic CRF.

Transformers with **CRF head** on token labels (NER) combine contextual representations with global sequence decoding - best of both worlds.

---

## Linear-Chain CRF Scoring and Partition Function

Log-score of label sequence $y_{1:T}$ given input $x$:

$$
S(y_{1:T}) = \sum_t \psi_t(y_t, x) + \sum_t \psi_{t,t+1}(y_t, y_{t+1}, x)
$$
> **Readable form:** Sum unary tag scores at each position plus pairwise transition scores - CRF probability $p(y|x) \propto \exp(S(y))$.

**Partition function** for normalization:

$$
Z(x) = \sum_{y_{1:T}} \exp(S(y_{1:T}))
$$
> **Readable form:** Sum over all label sequences - computed in $O(T L^2)$ for $L$ tags via forward DP (same skeleton as HMM forward).

**NER with BiLSTM-CRF:** BiLSTM emits $\psi_t$; learned transition matrix penalizes illegal BIO sequences (e.g., I-PER after B-LOC).

| Decode | Optimizes | Use when |
|--------|-----------|----------|
| Greedy per-token | Local max | Fast baseline |
| Viterbi on CRF | Global MAP path | Constraint grammar |
| Marginal per position | $\arg\max_y p(y_t \mid x)$ | Calibrated uncertainty |

---

## Worked Example: HMM Forward Log-Likelihood

For observed sequence $o_{1:T}$, forward messages $\alpha_t(j) = p(o_{1:t}, s_t=j)$:

$$
\alpha_t(j) = p(o_t \mid j) \sum_i \alpha_{t-1}(i) p(j \mid i)
$$
> **Readable form:** Likelihood of observations up to t landing in state j - dynamic programming avoids enumerating all $S^T$ state paths.

Log-domain implementation (Section 16.5 code) prevents underflow on long sequences - standard in speech decoders before end-to-end neural ASR.

---

## Tradeoff Summary

| Data regime | Prefer | Avoid |
|-------------|--------|-------|
| Small NER | BiLSTM-CRF | Huge transformer scratch |
| Long doc NER | Transformer + CRF head | Windowed HMM |
| Low-resource ASR | Pretrained E2E | From-scratch HMM-GMM |
| Tiny BN (Lab 16) | Exact elimination | MCMC |

---

## Factor Graph for RBM (Lab Connection)

RBM energy as factors:

$$
f(v, h) = \exp(b^\top v + c^\top h + v^\top W h)
$$
> **Readable form:** Single factor coupling all visible and hidden units - drawing this factor graph is Lab 16 exercise tying [Section 16.7](./section-07-deep-learning-as-graphical-models.md) to notation from [Section 16.1](./section-01-graphical-model-notation.md).

---

## When to Use Structured Models Today

| Scenario | Structured model | Modern alternative |
|----------|------------------|-------------------|
| Small data ASR | HMM-GMM | End-to-end Conformer |
| NER with label constraints | BiLSTM-CRF | Transformer + CRF head |
| Low-resource POS | Linear-chain CRF | Fine-tuned LLM |
| Exact marginal on small BN | Variable elimination | - |
| Image labeling grid | Grid CRF | Fully conv segmentation |

Structured models shine when **constraints** (grammar, biology, physics) must be enforced in output space.

---

## Connection to Course 4

Structured prediction interfaces with generative Course 4 chapters:

- **Diffusion** ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)) - temporal Markov chain structured over noise levels
- **VAE sequential models** ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)) - latent time series as chain BN
- **GANs for structured output** ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md)) - image-to-image with grid structure
- **Multimodal alignment** ([Chapter 13 - Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)) - sequence-sequence CRF-like alignment via attention
- **EBMs on graphs** ([Chapter 07 - Energy-Based Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)) - structured energy over configurations

---

## Common Pitfalls

1. **Using generative HMM when discriminative CRF fits better** - modeling $p(o)$ wastes capacity.
2. **Viterbi labels vs marginal per-position** - different optimal answers.
3. **CRF Z(x) intractable on long sequences** - use approximate inference or truncated DP.
4. **Ignoring label imbalance in CRF** - rare tags never predicted.
5. **Replacing structured decode with greedy** - violates constraint grammar.

---

## Key Takeaways

1. HMMs are chain BNs for sequential latent state inference - forward-backward and Viterbi.
2. CRFs discriminatively model label sequences with unary and pairwise potentials.
3. Neural emissions combine deep features with structured global decoding.
4. Structured models enforce output constraints; transformers often add CRF heads for sequence tasks.
5. Chapter 16 graphical foundations underpin Course 4 generative temporal and spatial models.

---

## Reflection Questions

1. Write HMM factorization as plate diagram for T timesteps.
2. Why does CRF avoid label bias problem of MEMM?
3. When does Viterbi differ from per-step marginal argmax?
4. Draw factor graph for 3-node BN from Section 16.2.
5. How does diffusion Markov chain relate to HMM structure?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.8. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Lafferty, J., et al. (2001). Conditional random fields: Probabilistic models for segmenting and labeling sequence data.
- Course 4 - [Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)
- Lab - [Lab 16: Graphical Model Inference](./section-lab-16-structured-probabilistic-models.md)

---

**Previous:** [Section 16.7 - Deep Learning as Graphical Models](./section-07-deep-learning-as-graphical-models.md)  
**Next:** [Chapter 17 - Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md) · [Section 17.1](../chapter-17-monte-carlo-methods/section-01-sampling-and-monte-carlo.md)



