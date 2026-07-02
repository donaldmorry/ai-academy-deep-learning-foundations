# Section 6.4: Architecture Design

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 6.4  
> **Prerequisites:** [Section 6.3](./section-03-hidden-units.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Architecture design** chooses how many layers, how many units per layer, and how the output layer matches the task. Goodfellow Chapter 6.4 discusses the **depth vs width** tradeoff, parameter budget allocation, and matching output dimensions to problem structure — decisions that affect [capacity](../../GLOSSARY.md#capacity), trainability, and compute cost.

There is no closed-form formula for optimal architecture; validation performance guides search ([Section 5.5](../chapter-05-machine-learning-basics/section-05-hyperparameters-and-validation.md)).

---

## Depth vs Width

**Depth** (number of layers): enables hierarchical feature composition — edges → textures → parts → objects.

**Width** (units per layer): enables parallel feature detectors at each level of abstraction.

| Strategy | Effect |
|----------|--------|
| Deeper, narrower | More sequential composition; fewer params per layer |
| Shallower, wider | More parallel features; approaches [universal approximation](./section-06-universal-approximation.md) with one fat layer |
| Deep + wide | High capacity — needs regularization and data |

Empirical rule: for similar parameter count, **deeper networks often generalize better** on structured data (vision, language) because they encode compositional priors.

---

## Parameter Count

For fully connected stack: input $n_0$, hidden layers $n_1, \ldots, n_{L-1}$, output $n_L$:

$$
\text{Params} = \sum_{l=1}^{L} (n_{l-1} + 1) \cdot n_l
$$
> **Readable form:** Per layer = (input dim + 1 bias) × output dim; sum over layers.

(+1 for bias per output unit)

```python
def count_mlp_params(layer_sizes):
    """layer_sizes = [784, 256, 128, 10]"""
    total = 0
    for i in range(1, len(layer_sizes)):
        n_in, n_out = layer_sizes[i-1], layer_sizes[i]
        total += (n_in + 1) * n_out
    return total

for arch in [[784, 256, 10], [784, 512, 256, 128, 10]]:
    print(f"{arch}: {count_mlp_params(arch):,} params")
```

---

## Tapering vs Constant Width

**Tapering** (decreasing width toward output): common pattern — expand then compress to class logits.

```
784 → 512 → 256 → 128 → 10
```

**Bottleneck** middle layers force compression — related to autoencoder design ([Chapter 14](../chapter-14-autoencoders/README.md)).

**Constant width:** simpler; used in some transformers (fixed model dimension $d_{\text{model}}$).

---

## Output Layer Design

| Task | Output dim | Activation |
|------|-----------|------------|
| Binary classification | 1 | Sigmoid / BCEWithLogits |
| $k$-class classification | $k$ | Softmax / CrossEntropy |
| Regression (scalar) | 1 | Linear |
| Regression (vector) | $d$ | Linear |
| Multi-label ($k$ labels) | $k$ | Sigmoid each |

Output dimension must match label structure exactly.

---

## Input and Output Shape Matching

Flattened MNIST: input 784, output 10.  
Tabular with 20 features, 3 classes: input 20, output 3.

**Mismatch** causes silent broadcasting bugs or runtime errors — always verify `model(x_batch).shape` vs `y_batch.shape`.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 512),
    nn.ReLU(),
    nn.Linear(512, 10)  # 10 classes
)

x = torch.randn(32, 1, 28, 28)
out = model(x)
assert out.shape == (32, 10), f"Expected (32,10), got {out.shape}"
```

---

## Architectural Search

Manual design + validation tuning remains common. Automated approaches:

- **Grid/random search** over depth, width ([Section 5.5](../chapter-05-machine-learning-basics/section-05-hyperparameters-and-validation.md))
- **Neural Architecture Search (NAS)** — learned architectures (EfficientNet, etc.)
- **Scaling laws** — predictable improvement from width/depth/data jointly

Start simple (2–3 hidden layers), increase capacity until validation plateaus.

---

## Inductive Bias Beyond MLP

Fully connected layers treat all inputs equally — no spatial structure. For images, [convolutional networks](../chapter-09-convolutional-networks/README.md) hard-code translation equivariance. For sequences, RNNs/transformers encode temporal structure.

Choose architecture matching data geometry — MLP on raw pixels works for MNIST but wastes parameters vs CNN.

---

## Common Mistakes

1. **Giant first layer on high-dim input** — millions of params in layer 1 alone; consider dimensionality reduction or conv layers.
2. **Output dim ≠ number of classes** — off-by-one or wrong $k$.
3. **Depth without residual connections** — very deep plain MLPs hard to train (ResNets solve this in conv land).
4. **Copying ImageNet architecture for tabular data** — mismatch of inductive bias.
5. **Ignoring parameter budget** — 100M-param MLP on 1000 samples will overfit.

---

## Key Takeaways

1. Depth enables hierarchical composition; width enables parallel features.
2. Parameter count grows with product of adjacent layer sizes.
3. Tapering toward output is a common and sensible pattern.
4. Output layer dimension and activation must match the task.
5. Match architecture inductive bias to data structure (MLP vs CNN vs transformer).

---

## Width Scaling Experiment

Compare architectures with equal parameter budget but different depth/width tradeoffs:

```python
import torch
import torch.nn as nn

def make_mlp(dims):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i+1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)

# ~200K params each (approximate)
deep_narrow = make_mlp([784, 256, 256, 256, 10])
wide_shallow = make_mlp([784, 512, 512, 10])

def count_params(m):
    return sum(p.numel() for p in m.parameters())

print(f"Deep (784-256³-10):  {count_params(deep_narrow):,} params")
print(f"Wide (784-512²-10):  {count_params(wide_shallow):,} params")
```

Train both on the same task and compare validation accuracy — depth often wins on compositional data when parameter counts are matched.

---

## Skip Connections Preview

Very deep **plain** MLPs suffer vanishing gradients. **Residual connections** (He et al., 2015) add the input to the layer output:

$$
\mathbf{h}^{(l+1)} = g(\mathbf{W}^{(l)}\mathbf{h}^{(l)} + \mathbf{b}^{(l)}) + \mathbf{h}^{(l)}
$$
> **Readable form:** Next layer = nonlinear transform of current layer plus the current layer itself.

ResNets ([Chapter 09](../chapter-09-convolutional-networks/README.md)) scale to 100+ layers; plain MLPs rarely exceed 5–10 hidden layers without residual paths. When designing deep feedforward stacks, consider skip connections if training stalls.

---

## Memory Footprint Estimation

Activation memory scales with batch size $b$, layer widths, and depth. For an MLP with layer sizes $[n_0, n_1, \ldots, n_L]$:

$$
\text{Activation memory} \approx b \sum_{l=1}^{L-1} n_l \times \text{bytes per float}
$$
> **Readable form:** Total activation storage ≈ batch size times sum of hidden layer widths times 4 bytes (float32).

```python
def estimate_activation_mb(layer_sizes, batch_size=64, bytes_per_elem=4):
    hidden_units = sum(layer_sizes[1:-1])
    bytes_total = batch_size * hidden_units * bytes_per_elem
    return bytes_total / (1024 ** 2)

arch = [784, 512, 512, 256, 10]
print(f"Activation memory: {estimate_activation_mb(arch, batch_size=128):.1f} MB")
```

Wider first layers dominate memory — another reason to taper or use domain-specific architectures instead of a single enormous fully connected layer.

---

## Reflection Questions

1. How does parameter count scale if you double the width of every layer?
2. When would a bottleneck architecture help representation learning?
3. Why is an MLP a poor default for image classification?
4. How do you verify input/output shape compatibility before training?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6.4. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: MLP](../../GLOSSARY.md#mlp) | [Capacity](../../GLOSSARY.md#capacity)

---

**Next:** [Section 6.5 — Backpropagation Derivation](./section-05-backpropagation-derivation.md)



