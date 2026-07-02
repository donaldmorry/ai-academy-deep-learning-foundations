# Section 1.4: Increasing Dataset and Model Scale

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 1.2 (scale trends)  
> **Prerequisites:** [Section 1.3 - Historical Trends](./section-03-historical-trends-in-deep-learning.md); [Course 1, Chapter 07 - Operationalizing Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Third Ingredient After Algorithm and Data

Goodfellow identifies a striking pattern: over decades, **datasets grew**, **models grew**, and **compute grew** - each trend reinforcing the others. [Deep learning](../../GLOSSARY.md#deep-learning) did not win only because [backpropagation](../../GLOSSARY.md#backpropagation) exists; it won because we could finally **feed** deep networks the data and FLOPs their capacity demands.

Analogy: building a skyscraper requires steel (compute), blueprints (algorithms), and tenants (data). 1986 had blueprints; 2012 had all three.

---

## Moore's Law and the Compute Explosion

**Moore's law** - transistor density doubling roughly every two years - delivered exponential growth in per-chip performance and memory. For neural networks, the critical shift was **GPU parallelism**: matrix multiplications that are sequential torture on CPUs become batch-friendly on GPUs.

| Era | Typical training hardware | Implication
|-----|---------------------------|-------------|
| 1980s | CPU, small nets | Hours for toy problems |
| 2000s | CPU clusters | Moderate-scale experiments |
| 2012+ | GPU / TPU | Million-weight models practical |
| 2020s | Multi-GPU / cloud TPU pods | Billion-parameter training |

> **Readable form:** Training a [neural network](../../GLOSSARY.md#neural-network) is mostly multiplying big matrices. GPUs are factories built for exactly that - like using a dishwasher instead of scrubbing each plate by hand.

Humorous analogy: asking a 1990s workstation to train ResNet-152 is like asking a bicycle to tow a freight train. The physics isn't immoral; it's mismatched.

```python
import numpy as np
import time

# Rough illustration: batched matmul scales with parallelism
N, M, K = 4096, 4096, 4096
A = np.random.randn(N, K)
B = np.random.randn(K, M)

t0 = time.perf_counter()
C = A @ B  # NumPy uses optimized BLAS (may use multiple threads)
elapsed = time.perf_counter() - t0

flops = 2 * N * M * K
print(f"Matrix multiply: {N}x{K} @ {K}x{M}")
print(f"Approx FLOPs: {flops:.2e}")
print(f"Time (CPU/BLAS): {elapsed:.3f}s")
# On GPU via PyTorch/JAX, same operation is often 10-100x faster at this scale
```

Cloud platforms ([Course 1, Chapter 07](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)) democratized access - you rent the freight train by the hour.

---

## Dataset Scale - From UCI to Internet-Scale

Classical ML papers often used datasets fitting on floppy disks:

| Dataset | Era | Rough size | Task
|---------|-----|------------|------|
| Iris | 1936 | 150 examples | Classification |
| MNIST | 1990s | 60K digits | Vision benchmark |
| ImageNet | 2009 | 1.2M labeled images | Object recognition |
| WebText / Common Crawl | 2010s+ | Billions of tokens | Language modeling |

Goodfellow emphasizes: **generalization improves with more diverse data**, especially for high-capacity models. A deep net with millions of parameters will memorize small datasets ([overfitting](../../GLOSSARY.md#overfitting) - see [Chapter 05](../chapter-05-machine-learning-basics/README.md)) unless regularized or fed more examples.

> **Readable form:** A huge model on a tiny dataset is a student with photographic memory but no life experience - perfect on homework, lost on the exam.

**ImageNet** was a **milestone** not only for size but for **community standardization** - one benchmark, comparable numbers, rapid progress visible year over year. AlexNet's 2012 victory was measurable because everyone ran the same race.

### The Data Flywheel

```
More data → better models → more users → more data
```

Search engines, social platforms, and mobile phones generated labeled and weakly-labeled data at industrial scale. Speech assistants logged queries; photo apps tagged faces (with privacy tradeoffs). Deep learning both consumed and accelerated this flywheel.

---

## Model Scale - Parameters, Layers, and Capacity

Model size tracks dataset size. Rough intuition from statistical learning: capacity must match problem complexity **and** data volume.

Parameter count growth (selected landmarks):

| Model | Year | Approx parameters | Notes
|-------|------|-------------------|-------|
| LeNet-5 | 1998 | ~60K | Deployed digit recognition |
| AlexNet | 2012 | ~60M | 8 layers, GPU trained |
| VGG-16 | 2014 | ~138M | Depth over fancy blocks |
| ResNet-152 | 2015 | ~60M | Very deep via skip connections |
| GPT-3 | 2020 | ~175B | Scale as research strategy |

For a feedforward layer, parameter count scales as:

$$
\text{\#params for layer } l: \quad n_{\text{in}}^{(l)} \times n_{\text{out}}^{(l)} + n_{\text{out}}^{(l)}
$$
> **Readable form:** Parameters in a layer equal (input size times output size) plus output biases.

Stack $L$ layers and depth multiplies representational power - but also memory for activations during [backpropagation](../../GLOSSARY.md#backpropagation).

```python
import numpy as np

def count_mlp_params(layer_sizes):
    """layer_sizes e.g. [784, 256, 128, 10]"""
    total = 0
    for i in range(len(layer_sizes) - 1):
        w = layer_sizes[i] * layer_sizes[i + 1]
        b = layer_sizes[i + 1]
        total += w + b
        print(f"  Layer {i+1}: {layer_sizes[i]} → {layer_sizes[i+1]} = {w+b:,} params")
    return total

print("Small MLP for MNIST-like input:")
count_mlp_params([784, 256, 128, 10])
```

> **Readable form:** Parameters are knobs the model turns during training. More knobs allow finer tuning - but only if you have enough examples to tell which turns are real patterns vs noise.

---

## Scaling Laws - When Bigger Helps

Empirical **scaling laws** (later formalized in language modeling research) show predictable loss improvements as model size, data, and compute increase together - until bottlenecks hit (data quality, optimization instability, evaluation saturation).

Goodfellow's 2016 framing: increasing scale was the **dominant** engineering trend enabling accuracy jumps ([Section 1.5](./section-05-increasing-accuracy-and-real-world-impact.md)). Not infinite - but consistent enough that industry bet billions on it.

Empirical **scaling laws** (Kaplan et al., 2020) model test loss as a power law in model size $N$, dataset size $D$, and compute $C$:

$$
L(N, D) \approx \left(\frac{N_c}{N}\right)^{\alpha_N} + \left(\frac{D_c}{D}\right)^{\alpha_D}
$$
> **Readable form:** Test loss decreases predictably as model size and dataset size grow - until you hit data or task ceilings. The exponents tell you which knob matters most at your current scale.

Tradeoffs engineers must manage:

| Scale up | Risk
|----------|------|
| More data | Label cost, bias, privacy |
| Bigger model | Training cost, inference latency |
| More epochs | Overfitting if data stale |

Always compare against a **strong baseline** at smaller scale ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Distributed Training Preview

When models exceed single-GPU memory, training splits across devices:

- **Data parallelism:** Same model, different mini-batches, gradient aggregation.
- **Model parallelism:** Layers or tensors partitioned across devices.

These are production concerns ([Chapter 12](../chapter-12-applications/README.md)) but originate from the simple fact: scale trends pushed networks beyond one chip's RAM.

---

## Key Takeaways

1. **Moore's law** and GPUs made large-scale [gradient descent](../../GLOSSARY.md#gradient-descent) practical.
2. Dataset size grew from hundreds to billions of examples - ImageNet as pivotal **milestone**.
3. Model capacity grew in parallel; depth and width exploit [representation learning](../../GLOSSARY.md#representation-learning).
4. Scale helps until data, compute budget, or task ceiling binds - not a free lunch.
5. The 2012 inflection was **joint**: AlexNet + ImageNet + CUDA-era GPUs.

---

## Reflection Questions

1. For a 500-row medical dataset, would you scale the model or simplify the architecture?
2. What privacy issues arise from the "data flywheel"?
3. How does parameter count relate to overfitting risk?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, §1.2 - Increasing Dataset Sizes, Model Sizes. [https://www.deeplearningbook.org/contents/intro.html](https://www.deeplearningbook.org/contents/intro.html)
- Deng, J., et al. (2009). ImageNet: A Large-Scale Hierarchical Image Database. [https://www.image-net.org/static_files/papers/imagenet_cvpr09.pdf](https://www.image-net.org/static_files/papers/imagenet_cvpr09.pdf)
- Kaplan, J., et al. (2020). Scaling Laws for Neural Language Models. [https://arxiv.org/abs/2001.08361](https://arxiv.org/abs/2001.08361)
- NVIDIA CUDA Platform. [https://developer.nvidia.com/cuda-zone](https://developer.nvidia.com/cuda-zone)
- Course 1 - [Operationalizing Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)

---

**Previous:** [Section 1.3 - Historical Trends](./section-03-historical-trends-in-deep-learning.md)  
**Next:** [Section 1.5 - Accuracy and Impact](./section-05-increasing-accuracy-and-real-world-impact.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
