# Lab 17: Monte Carlo Methods

> **Source:** Goodfellow et al., Chapter 17
> **Chapter:** [Monte Carlo Methods](./README.md)

---

**Lab 17 17: MCMC Sampling**

Sample from a 2-D multimodal distribution using Metropolis-Hastings and Gibbs sampling. Compare to importance sampling. Estimate the partition function of a small RBM via annealed importance sampling (simplified). Plot trace plots and autocorrelation to assess convergence.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np
import matplotlib.pyplot as plt

# Monte Carlo estimate of E[f(X)] for X ~ N(0, 1), f(x) = x^2
rng = np.random.default_rng(42)
n_samples = np.logspace(1, 5, 20, dtype=int)
estimates = []
for n in n_samples:
    x = rng.standard_normal(n)
    estimates.append(np.mean(x ** 2))

plt.semilogx(n_samples, estimates, "o-", label="MC estimate")
plt.axhline(1.0, color="r", linestyle="--", label="True E[X^2]=1")
plt.xlabel("Number of samples")
plt.ylabel("Estimate")
plt.legend()
plt.title("Monte Carlo convergence (Goodfellow Ch.17)")
plt.savefig("mc_convergence.png", dpi=120)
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

**Previous:** [Section 17.8](./section-08-ancestral-vs-mcmc-sampling.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
