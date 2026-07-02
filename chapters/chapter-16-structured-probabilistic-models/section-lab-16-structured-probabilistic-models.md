# Lab 16: Structured Probabilistic Models

> **Source:** Goodfellow et al., Chapter 16
> **Chapter:** [Structured Probabilistic Models](./README.md)

---

**Lab 16 16: Graphical Model Inference**

Define a small Bayesian network (≥5 nodes) for a domain of your choice. Implement ancestral sampling and exact inference for a polytree. Compare Gibbs sampling estimates to exact marginals. Draw the corresponding factor graph for an RBM.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 16-structured-probabilistic-models: Lab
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

**Previous:** [Section 16.8](./section-08-structured-models-in-practice.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
