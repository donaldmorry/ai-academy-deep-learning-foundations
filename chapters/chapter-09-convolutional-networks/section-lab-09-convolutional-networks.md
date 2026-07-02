# Lab 09: Convolutional Networks

> **Source:** Goodfellow et al., Chapter 9
> **Chapter:** [Convolutional Networks](./README.md)

---

**Lab 09 09: CNN Architectures on CIFAR-10**

Build a VGG-style and a ResNet-style CNN in PyTorch. Achieve >85% CIFAR-10 test accuracy. Visualize learned filters in the first conv layer. Fine-tune a pretrained ResNet on a small custom dataset and compare to training from scratch.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 09-convolutional-networks: Lab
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

**Previous:** [Section 09.9](./section-09-transfer-learning.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
