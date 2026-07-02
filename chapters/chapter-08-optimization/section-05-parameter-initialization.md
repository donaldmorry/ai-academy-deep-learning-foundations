# Section 8.5: Parameter Initialization

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.4  
> **Prerequisites:** [Section 8.4](./section-04-momentum-and-nesterov-accelerated-gradient.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Why Initialization Matters

Poor initialization can cause **vanishing or exploding activations** before training even begins. Gradients then fail to flow, and optimization never recovers. Goodfellow emphasizes that initialization sets the **starting scale** of signals through the network - it is not a minor detail.

---

## Symmetry Breaking

Neurons in the same layer with identical weights receive identical gradients and remain identical forever. Initialization must **break symmetry** with random noise:

$$
W_{ij} \sim \mathcal{N}(0, \sigma^2), \quad b_j = 0
$$
> **Readable form:** Weights drawn from zero-mean Gaussian with small variance; biases start at zero.

Never initialize all weights to the **same nonzero constant** - symmetry persists.

---

## Variance Propagation Analysis

For linear layer $\mathbf{h} = W\mathbf{x}$ with $n_{\text{in}}$ inputs, if $x_i$ have unit variance and $W_{ij}$ are i.i.d. zero-mean:

$$
\text{Var}(h_j) = n_{\text{in}} \cdot \text{Var}(W_{ij})
$$
> **Readable form:** Output variance = number of inputs times weight variance.

To maintain $\text{Var}(h_j) = \text{Var}(x_i)$:

$$
\text{Var}(W_{ij}) = \frac{1}{n_{\text{in}}}
$$
> **Readable form:** LeCun-style initialization sets weight variance inversely proportional to fan-in to stabilize activation scale.

This is the foundation of **Xavier/Glorot** initialization.

---

## Xavier (Glorot) Initialization

For **tanh** and **sigmoid** activations (symmetric, linear near zero):

W \sim \mathcal{U}\left(-\frac{\sqrt{6}}{\sqrt{n_{\text{in}} + n_{\text{out}}}}, \frac{\sqrt{6}}{\sqrt{n_{\text{in}} + n_{\text{out}}}}\right)
$$

or Gaussian with variance $2 / (n_{\text{in}} + n_{\text{out}})$.

$$
> **Readable form:** Xavier scales weights by the average of input and output fan - keeps forward and backward variances stable.

Balances variance for **forward pass** (fan-in) and **backward pass** (fan-out).

---

## He (Kaiming) Initialization

**ReLU** zeros half the activations on average, halving variance. He et al. (2015) scale for fan-in only:

$$
W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}}}\right)
$$
> **Readable form:** He initialization variance = 2 divided by number of inputs - compensates for ReLU killing half the signal.

For ReLU networks, **always prefer He** over Xavier.

```python
import torch.nn as nn

layer = nn.Linear(512, 256)
nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
nn.init.zeros_(layer.bias)
```

PyTorch `nn.Linear` defaults to $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$ - acceptable but explicit He is clearer.

---

## Initialization by Activation

| Activation | Recommended init |
|------------|------------------|
| ReLU, Leaky ReLU | He / Kaiming |
| tanh, sigmoid | Xavier / Glorot |
| SELU | Lecun normal ($1/n_{\text{in}}$) |
| Linear output | Small random or zeros |
| Softmax (implicit) | N/A - precedes loss |

---

## Bias Initialization

**Default:** $b = 0$ for hidden layers.

**Output layer for imbalanced classification:** initialize final bias to $\log(\pi_k / (1-\pi_k))$ where $\pi_k$ is class prior - starts predictions near correct class frequencies.

```python
prior = torch.tensor([0.9, 0.1])  # binary example
bias_init = torch.log(prior / (1 - prior))
model.fc.bias.data = bias_init
```

---

## Orthogonal Initialization

Initialize weight matrices as **orthogonal** (preserves norm exactly):

$$
W^\top W = I
$$
> **Readable form:** Orthogonal initialization makes columns of $W$ perpendicular and unit length, preserving signal norms more reliably.

Useful for RNNs to maintain gradient norm across time steps initially. PyTorch:

```python
nn.init.orthogonal_(rnn.weight_hh_l0)
```

---

## Output Layer Initialization

Final classification layer: small weights prevent initial logits from being extreme (softmax saturation). Some practitioners use Xavier with smaller gain.

For regression, scale output weights to match target variance.

---

## What Goes Wrong Without Proper Init

| Symptom | Cause |
|---------|-------|
| Activations → 0 (dead ReLU) | Weights too small |
| Activations → huge | Weights too large |
| Loss = NaN at step 0 | Exploding pre-activations |
| All neurons identical | Symmetric initialization |
| Loss flat forever | Dead neurons + tiny gradients |

---

## Batch Normalization Interaction

Batch norm ([Section 8.7](./section-07-batch-normalization.md)) reduces sensitivity to initialization by normalizing layer inputs. Networks with batch norm tolerate wider init ranges - but proper init still speeds early convergence.

---

## Residual Network Initialization

ResNet uses standard He init but scales **last batch norm gamma** in each residual block toward zero so blocks start near identity - training begins as a shallow network and deepens gradually.

---

## Transfer Learning Exception

When loading **pretrained weights**, only initialize new layers (classification head). Random init on backbone destroys learned features.

```python
# Freeze pretrained backbone
for param in backbone.parameters():
  param.requires_grad = False
# Head gets default init
head = nn.Linear(2048, num_classes)
```

---

## PyTorch Chapter-Wide Init

```python
def init_weights(m):
  if isinstance(m, nn.Linear):
    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
    if m.bias is not None:
      nn.init.zeros_(m.bias)
  elif isinstance(m, nn.Conv2d):
    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

model.apply(init_weights)
```

Apply after model construction, before training.

---

## Fan-In vs Fan-Out Mode

PyTorch `kaiming_normal_(weight, mode='fan_in')` vs `'fan_out'`:

- **fan_in:** preserve forward activation variance (default for layers)
- **fan_out:** preserve backward gradient variance

For conv layers, `fan_out` is common since spatial dimensions multiply fan.

---

## Depth and Init

Deeper networks compound variance errors. Without skip connections or batch norm, even correct per-layer init may fail at 50+ layers. **ResNet + He init + batch norm** is the proven combination.

---

## Key Takeaways

1. Initialization must **break symmetry** with random weights.
2. **Xavier** for tanh/sigmoid; **He** for ReLU - match activation nonlinearity.
3. Variance scales as $1/n_{\text{in}}$ (He uses $2/n_{\text{in}}$ for ReLU).
4. Biases default to zero; output biases can encode class priors.
5. Batch norm and skip connections reduce but do not eliminate init importance.

---

## Reflection Questions

1. Why does ReLU require different initialization than tanh?
2. What happens if all weights in a layer are initialized to zero?
3. How does He initialization derive the factor of 2?
4. When should you skip random initialization entirely?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 8.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*.
- He, K., et al. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet. *ICCV*.

---

**Next:** [Section 8.6 - Adaptive Learning Rates](./section-06-adaptive-learning-rates.md)
