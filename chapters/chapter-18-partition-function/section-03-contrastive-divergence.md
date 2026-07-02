# Section 18.3: Contrastive Divergence

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 18.2  
> **Prerequisites:** [Section 18.2](./section-02-exact-methods.md); [Chapter 17](../chapter-17-monte-carlo-methods/section-05-gibbs-sampling.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

CD-k approximates $\nabla\log Z$ with short Gibbs chains from data (Algorithms 18.2-18.3).

---

## CD update

$$
\Delta W\propto\mathbb{E}_{p_{\text{data}}}[vh^\top]-\mathbb{E}_{q_{\text{CD}}}[vh^\top]
$$
> **Readable form:** Data stats minus fantasy stats.


---

## RBM conditional

$$
P(h_j=1\mid\mathbf{v})=\sigma(c_j+\mathbf{v}^\top W_{:,j})
$$
> **Readable form:** Efficient Gibbs step.


---

**Spurious modes** (Fig. 18.2): CD rarely visits distant modes. **PCD** maintains persistent chains.

---

CD is not gradient of any function (Sutskever & Tieleman 2010).

---

```python
import numpy as np

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-500,500)))

def cd1(v,W,bv,bh,lr=0.1):
    h0=(np.random.rand(W.shape[1])<sigmoid(v@W+bh)).astype(float)
    v1=(np.random.rand(len(v))<sigmoid(h0@W.T+bv)).astype(float)
    W+=lr*(np.outer(v,h0)-np.outer(v1,h0))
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

**Contrastive Divergence** belongs to the part of Goodfellow et al. where exact computation often breaks and approximation becomes the central engineering skill. Read the section with three questions in mind:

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

**Next:** [Section 18.4 - Noise-Contrastive Estimation](./section-04-noise-contrastive-estimation.md)
