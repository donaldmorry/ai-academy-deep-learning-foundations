# Lab 10: Sequence Modeling: Recurrent and Recursive Nets

> **Source:** Goodfellow et al., Chapter 10
> **Chapter:** [Sequence Modeling: Recurrent and Recursive Nets](./README.md)

---

**Lab 10 10: Character-Level RNN Language Model**

Train an LSTM character-level language model on a text corpus. Generate samples at different temperatures. Implement a seq2seq model with attention for a simple reversal or translation task. Compare LSTM vs GRU training speed and perplexity.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Goodfellow 10-sequence-modeling: Lab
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

**Previous:** [Section 10.9](./section-09-practical-sequence-training.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
