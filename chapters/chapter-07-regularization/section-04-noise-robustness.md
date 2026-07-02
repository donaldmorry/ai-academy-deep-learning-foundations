# Section 7.4: Noise Robustness

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 7.5  
> **Prerequisites:** [Section 7.3](./section-03-dataset-augmentation.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Noise as a Regularizer

Adding noise during training prevents the model from relying on fragile, fine-grained patterns that do not generalize. Goodfellow unifies several techniques under **noise robustness**: corrupt inputs, weights, or labels so the network learns stable features.

Training with input noise:

$$
\tilde{\mathbf{x}} = \mathbf{x} + \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})
$$
> **Readable form:** Noisy input = original input plus Gaussian random noise with variance sigma-squared.

The model minimizes $\mathbb{E}_{\boldsymbol{\epsilon}}[L(f(\mathbf{x} + \boldsymbol{\epsilon}), y)]$ - it must perform well despite perturbation.

---

## Input Noise

**Mechanism:** Small Gaussian noise on pixels or features forces the network to use broad, redundant cues rather than single-pixel shortcuts.

**When useful:**

- Low-data regression (smooth the learned function)
- Denoising autoencoders ([Chapter 14](../chapter-14-autoencoders/README.md))
- Robustness to sensor noise in robotics

**When harmful:**

- High noise overwhelms signal
- Tasks requiring pixel-level precision (segmentation boundaries)

```python
import torch

def add_input_noise(x, sigma=0.1):
  """Add Gaussian noise during training only."""
  if model.training:
    return x + torch.randn_like(x) * sigma
  return x
```

Dataset augmentation ([Section 7.3](./section-03-dataset-augmentation.md)) is a **structured** form of input noise - rotations and crops are domain-informed perturbations rather than i.i.d. Gaussian.

---

## Weight Noise

Injecting noise into weights during forward pass:

$$
\tilde{\mathbf{w}} = \mathbf{w} + \boldsymbol{\eta}, \quad \boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma_w^2 \mathbf{I})
$$
> **Readable form:** Noisy weights = true weights plus Gaussian noise - simulates model uncertainty.

Related to **Bayesian neural networks** and **dropout** ([Section 7.6](./section-06-dropout.md)): dropout can be viewed as multiplicative binary noise on activations. Weight noise encourages solutions robust to small parameter perturbations.

---

## Label Smoothing

Hard one-hot labels $y_k = 1$ for the correct class and $0$ elsewhere encourage the model to push logits to extreme values - **overconfidence**. **Label smoothing** replaces hard targets with soft distributions:

$$
y_k' = (1 - \epsilon) \cdot \mathbb{1}[k = y] + \frac{\epsilon}{K}
$$
> **Readable form:** Smoothed label = (1-epsilon) on correct class + epsilon/K spread across all K classes.

For $\epsilon = 0.1$ and $K = 10$ classes: correct class gets 0.91, others get 0.01 each.

**Effects:**

- Prevents logit saturation (better calibration)
- Acts as regularizer on the output layer
- Standard in ImageNet training and Transformers

```python
import torch.nn.functional as F

def label_smooth_loss(logits, targets, num_classes, epsilon=0.1):
    log_probs = F.log_softmax(logits, dim=-1)
    with torch.no_grad():
        smooth = torch.zeros_like(logits).fill_(epsilon / num_classes)
        smooth.scatter_(1, targets.unsqueeze(1), 1.0 - epsilon + epsilon / num_classes)
    return -(smooth * log_probs).sum(dim=-1).mean()
```

---

## Connection to Denoising

A **denoising autoencoder** learns to reconstruct clean $\mathbf{x}$ from noisy $\tilde{\mathbf{x}}$:

$$
\min_\theta \; \mathbb{E}_{\boldsymbol{\epsilon}} \big[ \|\mathbf{x} - g(f(\mathbf{x} + \boldsymbol{\epsilon}; \theta); \theta')\|^2 \big]
$$
> **Readable form:** Minimize reconstruction error from encoding-decoding a corrupted input.

The encoder $f$ must capture robust structure; noise prevents identity mapping. Diffusion models ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)) extend this idea iteratively.

---

## Noise Injection vs Dropout

| Technique | Where noise applied | Typical rate |
|-----------|---------------------|--------------|
| Input noise | Features/pixels | $\sigma \in [0.01, 0.1]$ |
| Weight noise | Parameters | Small $\sigma_w$ |
| Dropout | Activations | $p \in [0.2, 0.5]$ |
| Label smoothing | Targets | $\epsilon \in [0.05, 0.2]$ |

Dropout is the dominant activation-noise method in deep nets; label smoothing is standard for classification heads. Raw input noise is more common in autoencoders and small-data regression.

---

## The Bias-Variance View

Noise injection **increases training error** (harder task) but often **decreases generalization error** - classic variance reduction. Too much noise causes underfitting: the model cannot learn the signal.

**Tuning strategy:** Start with mild noise; increase until validation metric stops improving. For label smoothing, $\epsilon = 0.1$ is a strong default for 1000-class problems; smaller for binary tasks.

---

## Adversarial Noise Preview

Random noise differs from **adversarial perturbations** ([Section 7.7](./section-07-adversarial-training.md)) - worst-case rather than average-case noise:

$$
\boldsymbol{\delta}^* = \arg\max_{\|\boldsymbol{\delta}\| \leq \epsilon} L(f(\mathbf{x} + \boldsymbol{\delta}), y)
$$
> **Readable form:** Adversarial noise = the small perturbation that maximizes loss - not random.

Adversarial training regularizes against a stronger threat model than Gaussian noise.

---

## Calibration and Expected Calibration Error

Overconfident models assign probability 0.99 to wrong predictions. **Expected Calibration Error (ECE)** measures the gap between confidence and accuracy across bins. Label smoothing and noise injection typically **lower ECE** even when top-1 accuracy is unchanged - critical for deployment where users trust probability outputs.

```python
def expected_calibration_error(confidences, predictions, labels, n_bins=10):
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            acc = (predictions[mask] == labels[mask]).float().mean()
            conf = confidences[mask].mean()
            ece += mask.float().mean() * (acc - conf).abs()
    return ece.item()
```

---

## Training with Noisy Targets in Regression

For regression, target noise $\tilde{y} = y + \epsilon$ encourages the model to predict the **conditional mean** $\mathbb{E}[y \mid \mathbf{x}]$ under squared loss - smoothing extreme labels. Outlier labels have reduced influence compared to memorizing every spike.

---

## When to Combine Noise Techniques

| Combination | Rationale |
|-------------|-----------|
| Label smoothing + dropout | Both reduce overconfidence; standard in Transformers |
| Input noise + augmentation | Augmentation for structure; Gaussian for sensor noise |
| Weight noise + L2 | Rarely needed together; L2 + dropout is more common |

Avoid stacking so many noise sources that the model cannot learn the underlying signal.

---

## Summary Table: Noise Types

| Noise type | Formula sketch | Primary effect |
|------------|----------------|----------------|
| Input | $\tilde{\mathbf{x}} = \mathbf{x} + \epsilon$ | Smooth features; denoising |
| Weight | $\tilde{\mathbf{w}} = \mathbf{w} + \eta$ | Robust parameters |
| Label | $y' = (1-\epsilon) y + \epsilon/K$ | Calibration; less overconfidence |
| Dropout | mask $\sim \text{Bernoulli}(p)$ | Ensemble; co-adaptation break |

Goodfellow groups these under a unified view: **perturb the learning problem** so the solution generalizes beyond the exact training samples.

---

## Key Takeaways

1. Noise on inputs, weights, or labels forces robust, redundant representations.
2. Label smoothing prevents overconfident logits and improves calibration.
3. Dataset augmentation is structured input noise with domain knowledge.
4. Denoising objectives connect noise injection to representation learning.
5. Tune noise strength on validation data - too much noise causes underfitting.

---

## Reflection Questions

1. Why does label smoothing help calibration even when accuracy is unchanged?
2. How is dropout related to multiplicative noise on activations?
3. When would input noise hurt more than help?
4. What is the difference between random noise and adversarial perturbations?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 7.5. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Szegedy, C., et al. (2016). Rethinking the Inception Architecture (label smoothing). [https://arxiv.org/abs/1512.00567](https://arxiv.org/abs/1512.00567)
- Course 3 - [Section 7.3: Dataset Augmentation](./section-03-dataset-augmentation.md)

---

**Next:** [Section 7.5 - Early Stopping](./section-05-early-stopping.md)



