# Section 12.1: Large-Scale Deep Learning

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 12.1  
> **Prerequisites:** [Chapter 11 - Practical Methodology](../chapter-11-practical-methodology/README.md); [Chapter 08 - Optimization](../chapter-08-optimization/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Why Scale Changes Everything

Goodfellow opens Chapter 12 by noting that deep learning's industrial impact depends not only on algorithms but on **scaling** - bigger datasets, bigger models, and distributed hardware. A model that trains overnight on one GPU may require weeks on a single machine when data reaches billions of examples and parameters reach billions of weights.

Analogy: a restaurant kitchen designed for ten covers per hour cannot serve a stadium by working harder. You need parallel stoves, prep stations, and coordinated timing. Distributed deep learning applies the same logic to matrix multiplications.

> **Readable form:** Scaling deep learning means splitting work across many machines so training finishes in reasonable time without sacrificing model quality.

---

## Data Parallelism

In **data parallelism**, each worker holds a full copy of the model and processes a different mini-batch. Gradients are averaged (or summed) across workers before each parameter update.

$$
\theta_{t+1} = \theta_t - \eta \cdot \frac{1}{K} \sum_{k=1}^{K} \nabla_\theta \mathcal{L}(\theta_t; \mathcal{B}_k)
$$
> **Readable form:** Update parameters by subtracting learning rate times the average gradient across K worker mini-batches.

| Aspect | Benefit | Cost |
|--------|---------|------|
| Throughput | Near-linear speedup with more GPUs | Communication overhead |
| Memory per GPU | Full model fits on each device | Model must fit on one GPU |
| Implementation | Straightforward in PyTorch DDP | Gradient sync latency |

```python
# Conceptual data-parallel step (PyTorch DDP handles sync internally)
import torch

def data_parallel_step(model, optim, batches):
    """Each rank computes grads on its batch; DDP all-reduces."""
    optim.zero_grad()
    total_loss = 0.0
    for x, y in batches:
        loss = model.training_loss(x, y)
        loss.backward()
        total_loss += loss.item()
    optim.step()  # after all_reduce on gradients
    return total_loss / len(batches)
```

**When to use:** model fits in GPU memory; dataset is huge; you want more examples per second.

---

## Model Parallelism

**Model parallelism** splits layers or tensors across devices when the model is too large for one GPU. A transformer layer's weight matrix might live half on GPU 0 and half on GPU 1.

$$
h = f\big(W^{(0)} x,\; W^{(1)} x\big) \quad \text{with } W^{(0)}, W^{(1)} \text{ on different devices}
$$
> **Readable form:** Split weight matrices across GPUs; each device computes part of the layer, then results combine.

Pipeline parallelism sequences micro-batches through stage groups - like an assembly line. Tensor parallelism shards individual operations (e.g., attention heads across devices).

| Strategy | Splits | Best for |
|----------|--------|----------|
| Data parallel | Mini-batches | Models that fit one GPU |
| Model parallel | Layers / tensors | Very large layers |
| Pipeline parallel | Depth stages | Very deep models |
| Expert parallel (MoE) | Sub-networks | Sparse activation patterns |

---

## Parameter Servers and All-Reduce

Early large-scale systems used **parameter servers**: workers push gradients to a central server that updates weights and broadcasts new parameters. Modern frameworks favor **ring all-reduce**, where GPUs exchange gradients in a ring topology without a single bottleneck.

```
GPU0 ──► GPU1
 ▲         │
 │         ▼
GPU3 ◄── GPU2
```

> **Readable form:** Ring all-reduce is a game of telephone where each GPU shares a chunk of gradients until everyone has the full average - no single master node.

Horovod, NCCL, and PyTorch's `DistributedDataParallel` implement these patterns. Communication time can dominate if models are small relative to batch size - **scaling efficiency** matters.

---

## Synchronous vs Asynchronous Training

**Synchronous SGD:** all workers wait for the slowest; gradients are from the same logical step. Stable but sensitive to stragglers.

**Asynchronous SGD:** workers update whenever ready; introduces **stale gradients**. Can speed wall-clock time but may hurt convergence unless learning rate is tuned down.

Goodfellow emphasizes that for most production vision and NLP training today, synchronous data parallelism with large batches (and learning rate warmup) is the default recipe.

---

## Large-Batch Training

Scaling batch size $B$ naively often requires scaling learning rate:

$$
\eta_{\text{new}} \approx \eta_{\text{base}} \cdot \frac{B_{\text{new}}}{B_{\text{base}}} \quad \text{(linear scaling rule, heuristic)}
$$
> **Readable form:** When you multiply batch size by k, try multiplying learning rate by k - but watch for instability.

Techniques like **LARS**, **LAMB**, and **gradient accumulation** help train with effective batch sizes of thousands without losing generalization. Gradient accumulation simulates large batches on limited hardware by summing gradients over several forward-backward passes before `optimizer.step()`.

```python
# Gradient accumulation on one GPU (simulates 4x batch)
accum_steps = 4
optim.zero_grad()
for step, (x, y) in enumerate(dataloader):
    loss = model(x, y) / accum_steps
    loss.backward()
    if (step + 1) % accum_steps == 0:
        optim.step()
        optim.zero_grad()
```

---

## Infrastructure Considerations

| Concern | Practice |
|---------|----------|
| Data loading | Multiple CPU workers, prefetching, sharded datasets |
| Checkpointing | Save every N steps to fault-tolerant storage |
| Mixed precision | FP16/BF16 for speed; loss scaling for stability |
| Monitoring | Track throughput (samples/sec), not just loss |

Cloud TPU pods and GPU clusters expose these patterns via Kubernetes job schedulers. For most learners, single-GPU training with gradient accumulation is the practical entry point before cluster orchestration.

---

## Model Compression and Dynamic Structure

Goodfellow also covers **model compression** (Buciluă et al., 2006): train a large regularized model, then distill into a smaller network that mimics its outputs - critical when inference runs on phones but training uses clusters.

**Dynamic structure** (cascades, mixture of experts, conditional computation) skips full-network evaluation on easy inputs. A face detector cascade runs cheap classifiers first and invokes expensive models only on promising regions - the same principle behind MoE routing in modern LLMs.

| Technique | Training cost | Inference cost | When to use |
|-----------|---------------|----------------|-------------|
| Full model | High | High | Research, abundant compute |
| Distillation | High then low | Low | Mobile deployment |
| Cascade / MoE | Medium | Variable | Rare-event detection, sparse experts |

---

## Connection to Generative Models

Training large **diffusion models** and **multimodal systems** in [Course 4, Chapter 08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md) and [Chapter 13](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md) routinely uses multi-GPU data parallelism and sometimes model parallelism. Stable Diffusion's U-Net and CLIP text encoder were trained at scales impossible on one consumer GPU.

Generative models also demand **enormous datasets** (LAION, WebText). The data pipeline engineering from this section - sharding, deduplication, filtering - is as critical as the architecture. [Course 4, Chapter 01](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-01-generative-modeling/README.md) frames why generative training at scale differs from discriminative fine-tuning.

---

## Common Pitfalls

1. **Under-provisioned data loaders** - GPUs idle while CPUs decode JPEGs.
2. **Non-determinism across ranks** - batch norm statistics must sync in distributed mode.
3. **Checkpoint corruption** - always verify restores before deleting old checkpoints.
4. **Ignoring communication cost** - tiny models may train *slower* distributed due to sync overhead.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Faster epoch on big data | Data parallelism | Oversized model on one GPU |
| Train 70B+ parameters | Model + pipeline parallel | Pure data parallel only |
| Reproducible research | Sync SGD, fixed seeds | Uncontrolled async updates |
| Laptop prototyping | Gradient accumulation | Full cluster setup first |

---

## PyTorch DistributedDataParallel Sketch

```python
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def setup(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def train_worker(rank, world_size, model, dataset):
    setup(rank, world_size)
    model = model.to(rank)
    ddp_model = DDP(model, device_ids=[rank])
    sampler = torch.utils.data.distributed.DistributedSampler(dataset)
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=32)
    optim = torch.optim.AdamW(ddp_model.parameters(), lr=3e-4)
    for epoch in range(10):
        sampler.set_epoch(epoch)
        for x, y in loader:
            x, y = x.to(rank), y.to(rank)
            loss = ddp_model.training_loss(x, y)
            optim.zero_grad()
            loss.backward()
            optim.step()
```

> **Readable form:** Each GPU runs the same script with a different rank; DDP averages gradients automatically after `backward()`.

Goodfellow notes that **fault tolerance** matters at scale: checkpoint to distributed filesystems, use elastic job schedulers, and design training to resume from the last consistent step. A week-long generative model run that dies at hour 167 without checkpoints is a research tragedy.

---

## Scaling Laws Preview

Empirical **scaling laws** (Ch. 1 and applications literature) show that validation loss often improves predictably with model size $N$, dataset size $D$, and compute $C$. While not a substitute for domain-specific methodology, they justify investment in larger batches and longer training when marginal data is available.

$$
L(N, D) \approx L_0 + a N^{-\alpha} + b D^{-\beta}
$$
> **Readable form:** Loss decreases as power laws of model and data size - more capacity and more data help, with diminishing returns.

This preview connects application-scale training to the generative frontier: GPT, Stable Diffusion, and CLIP all sit on the same scaling curve, differing in architecture and objective.

---

## Key Takeaways

1. Data parallelism replicates the model and splits batches; model parallelism splits the model across devices.
2. Ring all-reduce is the dominant gradient synchronization pattern in modern frameworks.
3. Large-batch training requires learning rate scaling and often gradient accumulation on limited hardware.
4. Infrastructure (I/O, checkpointing, mixed precision) determines realized throughput as much as FLOPs.
5. Generative models at production scale depend on the distributed training patterns from this section.

---

## Reflection Questions

1. When does communication overhead dominate compute in data parallelism?
2. Why might asynchronous SGD produce stale gradients, and when is that acceptable?
3. How does gradient accumulation change the effective batch size without more GPUs?
4. What scaling challenges arise when training a diffusion U-Net on billions of image-text pairs?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 12.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goyal, P., et al. (2017). Accurate, Large Minibatch SGD. [https://arxiv.org/abs/1706.02677](https://arxiv.org/abs/1706.02677)
- Course 4 - [Diffusion Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md)
- Course 4 - [Multimodal Models](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-13-multimodal-models/README.md)

---

**Next:** [Section 12.2 - Computer Vision Applications](./section-02-computer-vision-applications.md)
