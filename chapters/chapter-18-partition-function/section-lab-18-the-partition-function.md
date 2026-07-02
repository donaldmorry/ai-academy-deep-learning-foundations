# Lab 18: The Partition Function

> **Source:** Goodfellow et al., Chapter 18
> **Chapter:** [The Partition Function](./README.md)

---

**Lab 18 18: Training an RBM**

Implement a small RBM trained with contrastive divergence. Visualize learned filters and generate samples via Gibbs sampling. Compare CD-1 vs CD-k training stability. Attempt NCE on the same model and discuss scalability limits.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Tiny Ising-like energy: Z = sum_x exp(-E(x)) over 4 binary pixels
def energy(x, J=1.0, b=0.0):
    x = x.reshape(2, 2)
    pairwise = J * (x[0,0]*x[0,1] + x[0,1]*x[1,1] + x[0,0]*x[1,0] + x[0,1]*x[1,1])
    bias = b * x.sum()
    return -(pairwise + bias)

states = [np.array([int(b) for b in format(i, "04b")]) for i in range(16)]
log_Z = np.logaddexp.reduce([-energy(s) for s in states])
print(f"log Z = {log_Z:.4f}")  # tractable for 2x2; intractable at scale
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

**Previous:** [Section 18.8](./section-08-modern-implications.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
