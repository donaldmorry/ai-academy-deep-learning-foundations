# Section 18.2: Exact Methods

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 18.1  
> **Prerequisites:** [Section 18.1](./section-01-the-partition-function-challenge.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

Exact $Z$ when state space is tiny or fully factorized.

---

## Brute force

$$
Z=\sum_{\mathbf{x}\in\{0,1\}^d}\exp(-E(\mathbf{x}))
$$
> **Readable form:** Sum $2^d$ terms - diagnostic only.


---

## Autoregressive bypass

$$
p(\mathbf{x})=\prod_i p(x_i\mid\mathbf{x}_{<i})
$$
> **Readable form:** No global $Z$ over full vector.


---

RBMs still intractable after marginalizing $\mathbf{h}$. Always validate CD code on 4-8 bit toys.

---

```python
import numpy as np

def exact_Z_ring(n, J=1.0):
    return sum(np.exp(-(-J*sum(int(format(i,f'0{n}b')[j])*int(format(i,f'0{n}b')[(j+1)%n]) for j in range(n)))) for i in range(2**n))
```

---


## Key Vocabulary

| Term | Link |
|------|------|
| Generative model | [GLOSSARY.md](../../GLOSSARY.md#generative-model) |
| Latent variable | [GLOSSARY.md](../../GLOSSARY.md#latent-variable) |
| Variational autoencoder | [GLOSSARY.md](../../GLOSSARY.md#variational-autoencoder-vae) |
| GAN | [GLOSSARY.md](../../GLOSSARY.md#gan-generative-adversarial-network) |


---



---

## Implementation Checklist

- [ ] Validate on a toy model with known ground truth.
- [ ] Log hyperparameters controlling bias-variance tradeoffs.
- [ ] Track both training proxy and held-out evaluation metric.
- [ ] Save generative samples each epoch for visual diagnosis.
- [ ] Document failure modes: mode collapse, posterior collapse, NaN energies.

---

## Diagnostic Table

| Symptom | Likely cause | Remedy |
|---------|--------------|--------|
| NaN energies / loss | Learning rate too high | Reduce $\epsilon$; clip weights |
| Identical Gibbs samples | Poor mixing | PCD; more steps $k$ |
| High ELBO, poor samples | Loose $q$ | Richer posterior; check decoder |
| IS weight explosion | Bad proposal | Tempering; bridge distributions |
| Sharp but uniform samples | Mode collapse | Entropy bonus; unroll GAN |

---

## Mathematical Notation

| Symbol | Meaning |
|--------|---------|
| $\tilde{p}$ | Unnormalized density |
| $Z$ | Partition function |
| $q$ | Variational approximation |
| $\mathcal{L}$ | ELBO |
| $\theta$ | Model parameters |

See [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md) and [GLOSSARY.md](../../GLOSSARY.md).

---

## Extended Study Questions

Work on paper before the lab:

1. Which expectations in the objective are under $p_\text{data}$ vs $p_\theta$ vs $q$?
2. Draw a 4-node graphical model where this method succeeds vs fails.
3. Explain the method with one analogy and one equation to a peer.
4. Which [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md) chapter scales this idea to production?

---

## Historical Note

These techniques descend from classical graphical models and MCMC into deep pipelines.
Diffusion models, VAEs, and LLMs still optimize bounds or sample learned distributions -
the vocabulary changes; the intractability theme remains.

---

## Common Pitfalls

1. Using bounds as exact likelihood.
2. Skipping toy validation.
3. Ignoring support overlap.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Fidelity | Richer approximations | Over-simple mean-field |
| Compute | Amortized VI | Per-example MCMC |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Course 4 | [Generative DL](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md) |

---

## Key Takeaways

1. Connect theory to labs and Course 4 generative chapters.
2. Identify when exact computation fails and approximations apply.
3. Interpret each equation's readable form in plain language.
4. Compare bias-variance and compute costs across methods.
5. Relate Part III themes to modern generative AI practice.

---

## Reflection Questions

1. What is the defining equation?
2. Why is exact inference hard?
3. When prefer VI over MCMC?
4. Link to previous chapter?
5. Where in Course 4 does this scale?

---

---

## Research-Depth Enrichment

**Exact Methods** belongs to the part of Goodfellow et al. where exact computation often breaks and approximation becomes the central engineering skill. Read the section with three questions in mind:

1. What quantity would be easy to use if it were tractable?
2. Which approximation replaces it?
3. What bias, variance, or optimization instability does the approximation introduce?

### Derivation Trail

Start from the ideal objective, mark the intractable term, and write the substitute objective directly underneath it. Then annotate every expectation: whether samples come from the data distribution, the model distribution, a proposal distribution, or a variational approximation.

| Derivation checkpoint | What you should be able to say |
|-----------------------|--------------------------------|
| Objective | Which probability or energy is being optimized |
| Intractable part | Why exact summation, integration, or sampling is expensive |
| Approximation | What assumption makes computation possible |
| Diagnostic | How you would notice the approximation failing |

### Implementation Drill

Build a toy problem where the exact answer is known. Only then scale the method.

```python
def compare_exact_and_approx(exact_value, approx_value, tolerance=0.05):
    error = abs(exact_value - approx_value)
    return {"error": error, "passes": error <= tolerance}
```

This tiny check captures the habit that matters: approximations need reference cases, not just training curves.

### Failure Modes to Watch

| Symptom | Likely interpretation |
|---------|-----------------------|
| Objective improves but samples degrade | Training proxy is loose or biased |
| Estimates vary wildly across seeds | High-variance estimator or poor mixing |
| Reconstructions look good but generations fail | Latent distribution mismatch |
| Evaluation depends heavily on proposal choice | Support overlap is too weak |

### Study Plan

1. Re-derive the main equation without looking.
2. Implement the smallest possible numerical example.
3. Plot one diagnostic curve and one qualitative sample grid.
4. Compare this section to the matching Course 4 generative model.
5. Write one sentence naming the approximation's cost.

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 18. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- https://www.deeplearningbook.org/

---

**Next:** [Section 18.3 - Contrastive Divergence](./section-03-contrastive-divergence.md)
