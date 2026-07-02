# Section 16.6: Sampling Methods Preview

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 16.6  
> **Prerequisites:** [Section 16.5](./section-05-inference-overview.md); [Chapter 03 - Probability](../chapter-03-probability-information-theory/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## When Summing Is Impossible, Simulate

**Sampling** approximates expectations and marginals by drawing $x^{(s)} \sim p(x)$:

$$
\mathbb{E}_{p}[f(x)] \approx \frac{1}{S} \sum_{s=1}^{S} f(x^{(s)})
$$
> **Readable form:** Average of f over S samples from p approximates the expectation - Monte Carlo principle.

Goodfellow previews **ancestral sampling** (directed models), **Gibbs sampling** (undirected local updates), and motivation for **MCMC** when direct sampling is hard. Chapter 17 develops Monte Carlo methods fully.

Analogy: estimating average restaurant quality by sending many reviewers (samples) instead of interviewing every diner in the city (exact sum).

---

## Ancestral Sampling in Bayesian Networks

Topological order $x_1, \ldots, x_n$ respecting DAG:

1. Sample $x_1 \sim p(x_1)$
2. For $i = 2, \ldots, n$: sample $x_i \sim p(x_i \mid \mathrm{Pa}(x_i))$

$$
x^{(s)} \sim \prod_i p(x_i \mid \mathrm{Pa}(x_i))
$$
> **Readable form:** Draw each variable from its conditional given already-sampled parents - one pass generates exact joint sample.

Works when **conditionals are tractable** - neural autoregressive models (PixelCNN) sample sequentially; VAEs sample $z$ then $x \mid z$ ([Course 4, Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)).

```python
import numpy as np

def ancestral_sample(cpt_x1, cpt_x2_given_x1, cpt_x3_given_x2, n=1000):
    x1 = np.random.choice(len(cpt_x1), size=n, p=cpt_x1)
    x2 = np.array([np.random.choice(2, p=cpt_x2_given_x1[x1[i]]) for i in range(n)])
    x3 = np.array([np.random.choice(2, p=cpt_x3_given_x2[x2[i]]) for i in range(n)])
    return x1, x2, x3
```

---

## Gibbs Sampling

For target $p(x)$ hard to sample directly, **Gibbs** iterates full conditionals:

$$
x_i^{(t+1)} \sim p(x_i \mid x_{\setminus i}^{(t)})
$$
> **Readable form:** Update each coordinate from its conditional given all others fixed at current values - defines Markov chain with stationary distribution p.

Uses **Markov blanket** only ([Section 16.4](./section-04-conditional-independence.md)) - local updates in MRFs.

**Block Gibbs**: update groups (RBM: alternate all hidden, all visible).

| Requirement | Detail |
|-------------|--------|
| Full conditionals tractable | Common in MRFs with exponential family |
| Burn-in | Discard early samples until chain mixes |
| Thinning | Reduce autocorrelation among stored samples |

---

## MCMC Motivation

When neither ancestral nor Gibbs applies easily (complex energy, multimodal $p$), **Markov Chain Monte Carlo** constructs transition kernel $T(x' \mid x)$ leaving $p$ invariant:

$$
\int p(x) T(x' \mid x) \, dx = p(x')
$$
> **Readable form:** After many steps, chain samples approximate from target p - Metropolis-Hastings, Langevin (Chapter 17).

**Contrastive divergence** for RBMs: short Gibbs chains approximate gradient of log-likelihood without Z.

---

## Sampling vs Variational Inference

| Approach | Output | Bias | Cost per query |
|----------|--------|------|----------------|
| MCMC | Correlated samples | Asymptotically exact | Many steps |
| Variational | Parametric q | Biased | One forward pass if amortized |
| Ancestral | i.i.d. if factorized | Exact | One pass per sample |

VAEs choose variational; EBMs and diffusion often use MCMC or learned reverse process ([Course 4, Chapters 07-08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md)).

---

## Code Example: Gibbs on Ising Model

```python
import numpy as np

def gibbs_ising_chain(n_spins, W, b, steps=10000, burn=2000):
    s = np.random.choice([-1, 1], size=n_spins)
    samples = []
    for t in range(steps):
        i = t % n_spins
        field = b[i] + W[i] @ s - W[i, i] * s[i]
        p = 1 / (1 + np.exp(-2 * field))
        s[i] = 1 if np.random.rand() < p else -1
        if t >= burn:
            samples.append(s.copy())
    return np.array(samples)

# Monte Carlo estimate: E[s_i s_j] approx mean of s_i*s_j over samples
```

Compare burn-in diagnostics in [Chapter 17](../chapter-17-monte-carlo-methods/README.md).

---

## Effective Sample Size

MCMC samples are **correlated** - effective sample size (ESS) can be far below $S$:

$$
\mathrm{ESS} = \frac{S}{1 + 2\sum_{k=1}^{K} \rho_k}
$$
> **Readable form:** ESS equals raw count divided by autocorrelation penalty - high ρₖ means redundant samples.

Rule of thumb: collect until ESS $\geq 1000$ for stable mean estimates of smooth functionals - Chapter 17 covers diagnostics (R-hat, trace plots).

---

## Worked Example: Estimate Ising Magnetization

Target: $m = \mathbb{E}[s_1]$ under Boltzmann $p(s) \propto \exp(-\beta E(s))$.

1. Initialize random spins.
2. Run Gibbs 5000 steps; discard 1000 burn-in.
3. Average $s_1$ over remaining 4000 samples.

```python
def estimate_magnetization(samples):
    return samples[:, 0].mean()  # s_1 column

# stderr approx sigma / sqrt(ESS), not sqrt(S)
```

Compare to **ancestral** on BN when energy factorizes as directed generative model - no iterative chain needed.

---

## Tradeoff Summary

| Sampler | Needs Z? | i.i.d. samples? | Typical use |
|---------|----------|-------------------|-------------|
| Ancestral (BN) | No | Yes | VAE decode, autoregressive |
| Gibbs (MRF) | No | No (Markov) | RBM CD |
| Metropolis-Hastings | No | No | EBM, Bayesian posterior |
| Importance sampling | Yes (unnormalized) | Weighted | Rare events (Mod 17) |

[Chapter 17](../chapter-17-monte-carlo-methods/README.md) completes this preview with Metropolis-Hastings, convergence diagnostics, and MCMC roles in deep generative training.

---

## Deep Learning Sampling Connections

- **GAN generator** - single-step sample $z \to x$ ([Chapter 04 - GANs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md))
- **VAE** - $z \sim p(z)$, decode ([Chapter 03 - VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md))
- **Diffusion** - iterative reverse SDE, many steps ([Chapter 08 - Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md))
- **Langevin dynamics in EBMs** - MCMC from $\nabla_x \log p(x)$ ([Chapter 07 - EBMs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-07-energy-based-models/README.md))

---

## Common Pitfalls

1. **No burn-in on Gibbs** - biased toward initial state.
2. **Too few samples** - high variance Monte Carlo estimates.
3. **Autocorrelation ignored** - effective sample size $< S$.
4. **Gibbs on non-ergodic chain** - fails to explore all modes.
5. **Confusing ancestral with Gibbs** - ancestral is one-shot for BNs; Gibbs is iterative.

---

## Key Takeaways

1. Monte Carlo estimates expectations by averaging samples from p.
2. Ancestral sampling generates exact BN samples in topological order.
3. Gibbs sampling updates variables from full conditionals using Markov blankets.
4. MCMC handles intractable partitions when full conditionals or proposals exist.
5. Deep generative models combine fast learned samplers with classical MCMC ideas.

---

## Reflection Questions

1. Why does Gibbs leave p invariant under correct full conditionals?
2. When is ancestral sampling impossible for a BN?
3. What is burn-in and why discard samples?
4. How does CD-k use short Gibbs chains?
5. Compare diffusion sampling steps to one-shot VAE decode.
6. What is effective sample size and why does autocorrelation reduce it?

## Sampling Review Check

When you report a Monte Carlo estimate, include the number of raw samples, burn-in, and an effective-sample-size estimate. A long chain with high autocorrelation can be less informative than a shorter chain that mixes well.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 16.6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Course 3 - [Chapter 17 - Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md)
- Course 4 - [Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)

---

**Previous:** [Section 16.5 - Inference Overview](./section-05-inference-overview.md)  
**Next:** [Section 16.7 - Deep Learning as Graphical Models](./section-07-deep-learning-as-graphical-models.md)


