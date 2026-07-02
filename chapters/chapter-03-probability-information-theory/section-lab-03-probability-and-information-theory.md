# Lab 03: Probability and Information Theory

> **Source:** Goodfellow et al., Chapter 3
> **Chapter:** [Probability and Information Theory](./README.md)

---

**Lab 03 03: From Distributions to Loss Functions**

Fit a Gaussian to 1-D data via MLE. Derive and implement binary cross-entropy from Bernoulli MLE. Compute KL divergence between two Gaussians analytically and numerically. Show that minimizing cross-entropy equals minimizing KL to the empirical distribution.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 03-probability-information-theory: Lab
rng = np.random.default_rng(0)
samples = rng.standard_normal((1000, 2))
estimate = samples.mean(axis=0)
print("Monte Carlo mean estimate:", estimate)
```

---

## Deliverables Checklist

- [ ] Code runs end-to-end without errors
- [ ] Figures or samples saved with clear labels
- [ ] Short write-up (200-400 words) interpreting results
- [ ] Connection to at least two section topics from this chapter

---

## Submission Notes

Organize your notebook or script with markdown headers matching each lab step. Include random seeds for reproducibility. Document hardware (CPU/GPU) and runtime.

---

**Previous:** [Section 03.9](./section-09-maximum-likelihood.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
