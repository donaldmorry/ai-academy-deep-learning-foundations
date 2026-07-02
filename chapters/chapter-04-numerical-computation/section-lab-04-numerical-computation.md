# Lab 04: Numerical Computation

> **Source:** Goodfellow et al., Chapter 4
> **Chapter:** [Numerical Computation](./README.md)

---

**Lab 04 04: Numerical Stability Challenge**

Demonstrate softmax overflow on large logits and fix with log-sum-exp. Compare naive vs stable cross-entropy on extreme inputs. Plot loss landscape conditioning for a 2-D quadratic and a Rosenbrock function. Implement gradient checking for a small neural network layer.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 04-numerical-computation: Lab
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

**Previous:** [Section 04.8](./section-08-linear-least-squares.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
