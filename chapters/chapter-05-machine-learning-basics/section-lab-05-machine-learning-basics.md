# Lab 05: Machine Learning Basics

> **Source:** Goodfellow et al., Chapter 5
> **Chapter:** [Machine Learning Basics](./README.md)

---

**Lab 05 05: Bias-Variance and SGD**

On a polynomial regression task, plot train/test error vs model degree to demonstrate overfitting. Implement SGD for logistic regression from scratch and compare convergence to batch gradient descent. Add L2 regularization and show the effect on weight norms and generalization.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 05-machine-learning-basics: Lab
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

**Previous:** [Section 05.10](./section-10-building-machine-learning-algorithms.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
