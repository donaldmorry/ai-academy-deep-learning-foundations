# Lab 15: Representation Learning

> **Source:** Goodfellow et al., Chapter 15
> **Chapter:** [Representation Learning](./README.md)

---

**Lab 15 15: Transfer Learning Study**

Pretrain a CNN autoencoder on unlabeled images, then fine-tune a classifier with limited labels. Compare to training from scratch and ImageNet pretraining. Use linear probes on intermediate layers to measure representation quality at each depth.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 15-representation-learning: Lab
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

**Previous:** [Section 15.8](./section-08-evaluating-representations.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
