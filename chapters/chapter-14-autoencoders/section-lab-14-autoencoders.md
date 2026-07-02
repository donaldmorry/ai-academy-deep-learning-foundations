# Lab 14: Autoencoders

> **Source:** Goodfellow et al., Chapter 14
> **Chapter:** [Autoencoders](./README.md)

---

**Lab 14 14: Denoising Convolutional Autoencoder**

Train a convolutional autoencoder on MNIST with Gaussian noise corruption. Visualize reconstructions and 2-D latent space (via bottleneck or t-SNE). Use reconstruction error for anomaly detection on out-of-distribution digits. Compare undercomplete vs overcomplete with sparsity penalty.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 14-autoencoders: Lab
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

**Previous:** [Section 14.8](./section-08-implementation.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
