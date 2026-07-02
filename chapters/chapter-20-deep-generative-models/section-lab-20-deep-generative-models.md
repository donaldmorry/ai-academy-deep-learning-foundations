# Lab 20: Deep Generative Models

> **Source:** Goodfellow et al., Chapter 20
> **Chapter:** [Deep Generative Models](./README.md)

---

**Lab 20 20: Generative Model Capstone**

Train an RBM or deep belief network on MNIST and generate samples. Implement a simple autoregressive model (NADE-style) for comparison. Evaluate both with log-likelihood estimates and visual sample quality. Write a 2-page roadmap connecting this work to three Course 4 chapters (VAE, GAN, Diffusion) you plan to study next.

---

## Starter Code

Use this scaffold; extend it to meet all deliverables.

```python
import numpy as np

# RBM energy and Gibbs sampling (binary units)
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

class TinyRBM:
    def __init__(self, n_vis=6, n_hid=3, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.1, (n_vis, n_hid))
        self.bv = np.zeros(n_vis)
        self.bh = np.zeros(n_hid)

    def energy(self, v, h):
        return -(v @ self.W @ h + self.bv @ v + self.bh @ h)

    def gibbs_h(self, v):
        return (rng := np.random.default_rng()).binomial(1, sigmoid(v @ self.W + self.bh))

    def gibbs_v(self, h):
        return np.random.default_rng().binomial(1, sigmoid(h @ self.W.T + self.bv))

rbm = TinyRBM()
v = np.random.randint(0, 2, 6)
for _ in range(50):
    h = rbm.gibbs_h(v)
    v = rbm.gibbs_v(h)
print("Gibbs sample v:", v)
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

**Previous:** [Section 20.8](./section-08-part-iii-synthesis.md)
**Next:** [Chapter README](./README.md)

## Extension

Document one experiment varying a key hyperparameter and plot the result.
Compare against the textbook's recommendations in the chapter README.

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
