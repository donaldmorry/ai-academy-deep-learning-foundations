# Section 11.5: Debugging Strategies

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 11.5  
> **Prerequisites:** [Section 11.4](./section-04-selecting-hyperparameters.md); [Chapter 04 — Numerical Computation](../chapter-04-numerical-computation/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

When a machine learning system performs poorly, it is hard to know whether the **algorithm** is wrong or the **implementation** is buggy. Neural nets compound the problem: adaptive parts can compensate for broken parts — wrong bias updates may be masked by weight adjustments.

Goodfellow's debugging strategies either (1) construct cases where correct behavior is predictable, or (2) **isolate one component** for testing. This section systematizes those tests before you change architecture or collect data.

---

## Why ML Debugging Is Hard

1. **No ground-truth expected output** — 5% test error on a new task might be optimal or catastrophic.
2. **Distributed failure** — a bad gradient on biases may be hidden if weights adapt to negative biases.
3. **Evaluation bugs** — train/test preprocessing mismatch can look like overfitting.

Example bug from the text — bias update without gradient:

$$
\mathbf{b} \leftarrow \mathbf{b} - \alpha
$$
> **Readable form:** Biases shrink by learning rate every step, ignoring $\partial L / \partial \mathbf{b}$ — not valid gradient descent.

The network may still learn something plausible depending on input distribution.

---

## Strategy 1: Visualize the Model in Action

Do not rely only on scalar metrics. **Look at outputs:**

- Object detection: draw boxes on images.
- Speech generation: listen to samples.
- Transcription: show predicted strings on crops.

**Evaluation bugs** are among the most devastating — they make broken systems look successful. Visual inspection catches misaligned preprocessing, wrong label order, and broken decoders early.

---

## Strategy 2: Visualize the Worst Mistakes

Sort examples by model **confidence** on incorrect predictions. High-confidence errors reveal systematic pipeline bugs.

**Street View case:** the transcription network assigned very low probability to correct labels on crops where the **digit detector cropped too tightly** — digits were cut off ("1849" → "849"). Fixing detection/cropping width improved the full system without weeks on the detector's classification accuracy alone ([Section 11.6](./section-06-error-analysis.md)).

Use softmax probabilities (or sequence log-prob) as a confidence proxy — they are often **overconfident** but still rank hard examples well.

---

## Strategy 3: Reason from Train and Test Error

| Train error | Test error | Likely diagnosis |
|-------------|------------|------------------|
| Low | High | Algorithmic overfitting OR test pipeline bug |
| High | High | Underfitting OR training bug OR wrong capacity |
| Low | Low | Success (for chosen metric) |

**Low train, high test:** training loop probably works; check test reload, augmentation mismatch, data leakage.

**Both high:** run **tiny-dataset** and **gradient** tests below before blaming the algorithm.

---

## Strategy 4: Fit a Tiny Dataset

If training error is high, distinguish **underfitting** from **software defect**.

Even small models should **memorize** a handful of examples:
- One classification example → set output biases correctly.
- One autoencoder image → near-zero reconstruction loss.
- Few examples → near-perfect training accuracy after many epochs.

If the model cannot overfit 10 examples, suspect:
- Wrong loss sign or reduction (mean vs. sum).
- Frozen parameters accidentally.
- Labels misaligned with inputs.
- Learning rate zero or gradients not flowing.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_single_example():
    """Logistic regression on one point should reach ~0 loss."""
    x = np.array([1.0, -0.5, 2.0])
    y = 1
    w = np.zeros_like(x)
    b = 0.0
    lr = 0.5
    for step in range(500):
        z = w @ x + b
        p = sigmoid(z)
        # dL/dz for cross-entropy with logistic
        dz = p - y
        w -= lr * dz * x
        b -= lr * dz
    p_final = sigmoid(w @ x + b)
    print(f"After overfit-1: p={p_final:.6f}, loss={-np.log(p_final+1e-12):.6f}")

train_single_example()
```

---

## Strategy 5: Gradient Checking

When implementing custom backward passes, compare **automatic differentiation** to **finite differences**.

Forward difference:

$$
f'(\mathbf{x}) \approx \frac{f(\mathbf{x} + \epsilon) - f(\mathbf{x})}{\epsilon}
$$
> **Readable form:** Derivative ≈ small change in output divided by $\epsilon$.

Centered difference (more accurate):

$$
f'(\mathbf{x}) \approx \frac{f(\mathbf{x} + \frac{\epsilon}{2}) - f(\mathbf{x} - \frac{\epsilon}{2})}{\epsilon}
$$
> **Readable form:** Use symmetric perturbations above and below $\mathbf{x}$.

For vector functions $\mathbf{g}: \mathbb{R}^m \to \mathbb{R}^n$, test scalar projection $f(\mathbf{x}) = \mathbf{u}^\top \mathbf{g}(\mathbf{v}\mathbf{x})$ with random $\mathbf{u}, \mathbf{v}$ — repeat with multiple draws.

Choose $\epsilon$ large enough to avoid floating-point cancellation (often $10^{-4}$ to $10^{-7}$ for float64).

```python
import numpy as np

def f(x):
    return np.array([x[0]**2 + 0.5 * x[1], np.sin(x[0])])

def analytic_jacobian(x):
    return np.array([[2*x[0], 0.5],
                     [np.cos(x[0]), 0.0]])

def numeric_jacobian(x, eps=1e-5):
    J = np.zeros((2, 2))
    for j in range(2):
        dx = np.zeros_like(x)
        dx[j] = eps
        J[:, j] = (f(x + dx) - f(x - dx)) / (2 * eps)
    return J

x = np.array([0.7, -1.2])
J_num = numeric_jacobian(x)
J_ana = analytic_jacobian(x)
print("max |J_num - J_ana|:", np.max(np.abs(J_num - J_ana)))
```

Relative error should be $\ll 10^{-3}$ for stable implementations.

---

## Strategy 6: Monitor Activations and Gradients

Over one epoch (or thousands of steps), log histograms of:

- **Pre-activation values** — ReLU "dead units" (always off); tanh saturation.
- **Parameter gradients** — vanishing or exploding ([vanishing gradient](../../GLOSSARY.md#vanishing-gradient)).
- **Update-to-parameter ratio** — Bottou (2015): updates $\approx 10^{-2}$ of parameter magnitude per minibatch is a healthy scale; 50% or 0.001% signals trouble.

Sparse data (NLP): some embeddings update rarely — track per-parameter step counts.

---

## Strategy 7: Verify Algorithm Guarantees

Some optimizers guarantee monotonic decrease of objective (under ideal conditions), zero gradient at convergence, or zero gradient w.r.t. subsets. Check with tolerance for floating-point error — guarantees should hold approximately.

---

## Worked Example: Debugging Workflow

1. **Metric looks wrong** → visualize 20 predictions.
2. **High-confidence errors cluster** → inspect preprocessing (Street View cropping).
3. **Cannot overfit 32 images** → gradient check custom conv backward.
4. **Can overfit, but val bad** → return to [Section 11.3](./section-03-determining-whether-to-gather-more-data.md) / [11.4](./section-04-selecting-hyperparameters.md).
5. **Log activation histograms** → find dead ReLUs after bad init.

---

## Common Mistakes

1. **Changing architecture before overfit test** — masks implementation bugs.
2. **Single random projection in grad check** — misses errors orthogonal to test direction.
3. **Only monitoring loss** — accuracy can improve while calibration breaks.
4. **Different code paths train vs. eval** — dropout/BN mode bugs.
5. **Ignoring data order** — shuffled labels pass shape checks but never learn.

---

## Connections

- **Numerical stability:** [Chapter 04](../chapter-04-numerical-computation/README.md).
- **Error analysis on failures:** [Section 11.6](./section-06-error-analysis.md).
- **Reproducible debug runs:** [Section 11.8](./section-08-reproducibility.md).
- **Initialization:** [Chapter 06](../chapter-06-deep-feedforward-networks/README.md).

---

## Key Takeaways

1. Visualize outputs and worst mistakes — metrics alone mislead.
2. Train vs. test error patterns narrow bug vs. algorithm hypotheses.
3. Overfitting a tiny dataset is the fastest implementation sanity check.
4. Finite-difference gradients catch custom backward errors.
5. Activation and update magnitudes diagnose optimization pathologies early.

---

## Reflection Questions

1. Why can wrong bias updates remain hidden during training?
2. What would you check first if MNIST training accuracy stays at ~10%?
3. When is centered finite difference worth the extra function evaluations?
4. How does an evaluation bug differ from overfitting in logged metrics?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 11.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bottou, L. (2015). Stochastic Gradient Descent Tricks.
- Squire, G., & Trapp, W. (1998). Using Complex Variables to Estimate Derivatives of Real Functions.

---

**Previous:** [Section 11.4 — Selecting Hyperparameters](./section-04-selecting-hyperparameters.md)  
**Next:** [Section 11.6 — Error Analysis](./section-06-error-analysis.md)



