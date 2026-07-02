# Lab 06: Deep Feedforward Networks

> **Source:** Goodfellow et al., Chapter 6
> **Chapter:** [Deep Feedforward Networks](./README.md)

---

**Lab 06 06: MLP from Scratch**

Implement a fully connected network in NumPy that solves XOR and classifies MNIST digits (≥95% test accuracy). Derive and unit-test gradients for affine and ReLU layers. Match PyTorch autograd gradients on identical inputs. Visualize hidden layer activations for misclassified digits.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 06-deep-feedforward-networks: Lab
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

**Previous:** [Section 06.9](./section-09-pytorch-autograd-comparison.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
