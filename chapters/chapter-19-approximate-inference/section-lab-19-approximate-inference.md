# Lab 19: Approximate Inference

> **Source:** Goodfellow et al., Chapter 19
> **Chapter:** [Approximate Inference](./README.md)

---

**Lab 19 19: Variational Autoencoder**

Implement a VAE on MNIST from scratch: encoder, reparameterization, decoder, ELBO loss with reconstruction + KL terms. Visualize the latent space and interpolate between digits. Compare reconstruction quality to a deterministic autoencoder from Chapter 14.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# Mean-field VI for Gaussian posterior (toy ELBO)
def elbo(mu_q, log_var_q, mu_p=0.0, var_p=1.0, x_obs=1.5, var_lik=0.5):
    kl = 0.5 * (log_var_q - np.log(var_p) + (var_p + (mu_q - mu_p)**2) / np.exp(log_var_q) - 1)
    var_q = np.exp(log_var_q)
    expected_log_lik = -0.5 * np.log(2 * np.pi * var_lik) - 0.5 * (x_obs**2 - 2*x_obs*mu_q + var_q + mu_q**2) / var_lik
    return expected_log_lik - kl

# Coordinate ascent on mu_q, log_var_q
mu_q, log_var_q = 0.0, 0.0
for _ in range(100):
    log_var_q = np.log(var_lik * var_p / (var_lik + var_p))
    mu_q = (var_p * x_obs + var_lik * mu_p) / (var_p + var_lik)
print(f"VI posterior mean: {mu_q:.3f}, log-var: {log_var_q:.3f}")
print(f"ELBO: {elbo(mu_q, log_var_q, x_obs=x_obs):.3f}")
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

**Previous:** [Section 19.8](./section-08-advanced-vi-preview.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
