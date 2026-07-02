# Section 18.1: The Partition Function Challenge

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 18  
> **Prerequisites:** [Chapter 17 - Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md); [Chapter 16 - Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Introduction

Goodfellow Chapter 18 confronts the **partition function** $Z(\theta)$ for undirected models from Chapter 16. For [generative models](../../GLOSSARY.md#generative-model), normalization is often the hardest part.

---

## Normalization

$$
p(\mathbf{x};\theta)=\frac{1}{Z(\theta)}\tilde{p}(\mathbf{x};\theta),\quad Z(\theta)=\sum_{\mathbf{x}}\tilde{p}(\mathbf{x};\theta)
$$
> **Readable form:** Probability = unnormalized score / partition function.


---

## Log-likelihood gradient

$$
\nabla_\theta\log p(\mathbf{x};\theta)=\nabla_\theta\log\tilde{p}(\mathbf{x};\theta)-\nabla_\theta\log Z(\theta)
$$
> **Readable form:** Positive phase minus negative phase.


---

## Gradient of log Z

$$
\nabla_\theta\log Z=\mathbb{E}_{\mathbf{x}\sim p(\mathbf{x};\theta)}[\nabla_\theta\log\tilde{p}(\mathbf{x};\theta)]
$$
> **Readable form:** Expectation under model - needs MCMC or bypass.


---

## Positive vs Negative Phase

| Phase | Source | Effect |
|-------|--------|--------|
| Positive | $p_\text{data}$ | Increase $\log\tilde{p}$ on data |
| Negative | $p_\theta$ | Decrease $\log\tilde{p}$ on samples |

Figure 18.1 in Goodfellow illustrates the balance.

---

## Intractability

$d$ binary variables $\Rightarrow$ $2^d$ terms in $Z$. MNIST RBMs: $2^{784}$. Long & Servedio (2010) prove hardness for RBMs.

---

## Code: Tiny Exact $Z$

```python
import numpy as np

def energy(x, J=1.0):
    x = x.reshape(2, 2)
    return -J*(x[0,0]*x[0,1]+x[0,1]*x[1,1]+x[0,0]*x[1,0]+x[0,1]*x[1,1])

states = [np.array([int(b) for b in format(i, "04b")]) for i in range(16)]
log_Z = np.logaddexp.reduce([-energy(s) for s in states])
print(f"log Z = {log_Z:.4f}")
```

---

## Chapter Roadmap

| Section | Method |
|--------|--------|
| 18.2 | Exact enumeration |
| 18.3 | Contrastive divergence |
| 18.4 | NCE |
| 18.5 | Pseudolikelihood |
| 18.6 | Score matching |
| 18.7 | AIS |
| 18.8 | Modern bypass → [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md) |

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

1. Treating $\tilde{p}$ as probability.
2. Too few Gibbs steps.
3. Ignoring $2^d$.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Exact $Z$ | ≤20 bits | Image RBMs |
| Training | CD/PCD | Naive MCMC/ step |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Gibbs | [Chapter 17](../chapter-17-monte-carlo-methods/README.md) |
| GANs | [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md) |

---

## Key Takeaways

1. $Z$ normalizes undirected models; exact sums fail at scale.
2. ML gradient decomposes into positive and negative phases.
3. $\nabla\log Z$ requires model samples.
4. RBMs illustrate easy positive, hard negative phase.
5. Modern models often bypass $Z$.

---

## Reflection Questions

1. Why is $\nabla_\theta\log Z$ difficult?
2. Explain positive vs negative phase.
3. When is enumeration feasible?
4. How do RBMs fit this picture?
5. Name three bypass strategies.

---

---

## Research-Depth Enrichment

**The Partition Function Challenge** belongs to the part of Goodfellow et al. where exact computation often breaks and approximation becomes the central engineering skill. Read the section with three questions in mind:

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
- Long & Servedio (2010). *NeurIPS*.
- [Chapter 17](../chapter-17-monte-carlo-methods/README.md)

---

**Next:** [Section 18.2 - Exact Methods](./section-02-exact-methods.md)



