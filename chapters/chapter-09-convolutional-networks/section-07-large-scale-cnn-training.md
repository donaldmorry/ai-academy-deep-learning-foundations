# Section 9.7: Large-Scale CNN Training

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 9.7  
> **Prerequisites:** [Section 9.6](./section-06-classic-architectures.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Scaling Beyond One GPU

Training ResNet-50 on ImageNet (1.2M images, 224×224) requires **distributed computation**, efficient data pipelines, and memory optimizations. Goodfellow discusses strategies for large-scale CNN training that remain essential for modern vision and multimodal models.

---

## Data Parallelism

**Data parallel (DP):** replicate model on each GPU; split batch across devices; synchronize gradients.

```
GPU 0: batch 0-31  ─┐
GPU 1: batch 32-63 ─┼─ all-reduce gradients → update all replicas
GPU 2: batch 64-95 ─┤
GPU 3: batch 96-127─┘
```

Effective batch size = $b \times \text{num\_GPUs}$. Apply **linear LR scaling** ([Section 8.3](../chapter-08-optimization/section-03-basic-algorithms.md)).

```python
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

model = MyCNN().cuda()
model = DDP(model, device_ids=[local_rank])
```

**DDP** (DistributedDataParallel) preferred over `DataParallel` - lower overhead, scales to many nodes.

---

## Model Parallelism

Split **layers across GPUs** when model exceeds single-GPU memory:

```
GPU 0: layers 1-20
GPU 1: layers 21-40
GPU 2: layers 41-50 + classifier
```

Less common for CNNs (models usually fit one GPU) but essential for very large vision transformers and video models.

---

## Mixed Precision Training

FP16 forward/backward, FP32 master weights:

| Precision | Benefit |
|-----------|---------|
| FP16 compute | 2× faster tensor cores; half memory |
| FP32 master weights | Numerical stability |
| Loss scaling | Prevents gradient underflow |

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
  loss = criterion(model(x), y)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

Standard for ImageNet training on V100/A100 GPUs.

---

## Input Pipeline Optimization

GPUs starve when data loading is slow:

| Technique | Purpose |
|-----------|---------|
| `num_workers > 0` | Parallel CPU loading |
| `pin_memory=True` | Faster CPU→GPU transfer |
| Prefetching | Load next batch during compute |
| JPEG decoding on CPU | `torchvision.io` accelerated decode |
| WebDataset / TFRecord | Sequential read for huge datasets |

```python
loader = DataLoader(dataset, batch_size=256, shuffle=True,
                    num_workers=8, pin_memory=True,
                    persistent_workers=True)
```

**Rule of thumb:** GPU utilization should stay above 90%. If not, fix the data pipeline first.

---

## Batch Size and Learning Rate

Goyal et al. (2017) trained ImageNet in 1 hour with batch size 8192:

$$
\eta_{\text{new}} = \eta_{\text{base}} \cdot \frac{b_{\text{new}}}{b_{\text{base}}}
$$
> **Readable form:** Scale learning rate linearly when scaling batch size - maintain optimization dynamics.

Add **linear warmup** for first epochs when using large batches.

---

## Sync Batch Normalization

Standard batch norm statistics are per-GPU - ineffective with small per-device batches. **SyncBN** aggregates statistics across all GPUs:

```python
model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
```

Critical for detection/segmentation with batch size 1-2 per GPU.

---

## Gradient Accumulation at Scale

When memory limits per-GPU batch:

```python
accum_steps = 8  # effective batch = b * accum_steps * num_gpus
for i, (x, y) in enumerate(loader):
  loss = criterion(model(x), y) / accum_steps
  loss.backward()
  if (i + 1) % accum_steps == 0:
    optimizer.step()
    optimizer.zero_grad()
```

---

## Checkpointing and Fault Tolerance

Large jobs crash - save checkpoints frequently:

```python
torch.save({
  'epoch': epoch,
  'model_state_dict': model.state_dict(),
  'optimizer_state_dict': optimizer.state_dict(),
  'scheduler_state_dict': scheduler.state_dict(),
  'loss': val_loss,
}, f'checkpoint_epoch_{epoch}.pt')
```

Resume training to avoid restarting 90-epoch ImageNet runs from scratch.

---

## ImageNet Training Recipe (ResNet-50)

Typical hyperparameters:

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | SGD + momentum 0.9 |
| LR | 0.1 × batch/256, step decay |
| Weight decay | 1e-4 |
| Batch size | 256 (global) |
| Epochs | 90 |
| Augmentation | RandomResizedCrop, flip, color jitter |
| Label smoothing | 0.1 (optional) |

---

## Multi-Node Training

Launch across machines with `torchrun`:

```bash
torchrun --nproc_per_node=8 --nnodes=4 \
  --node_rank=$NODE_RANK --master_addr=$MASTER \
  train.py --batch-size 32
```

Requires InfiniBand or fast Ethernet for gradient all-reduce at scale.

---

## Memory Optimization Techniques

| Technique | Savings |
|-----------|---------|
| Gradient checkpointing | Recompute activations - trade compute for memory |
| Smaller input crops during search | Faster iteration |
| Frozen backbone fine-tuning | Train only head |
| Channels last memory format | Tensor core efficiency on NVIDIA |

```python
model = model.to(memory_format=torch.channels_last)
x = x.to(memory_format=torch.channels_last)
```

---

## Monitoring at Scale

Log to TensorBoard, W&B, or MLflow:

- Throughput (images/sec)
- GPU memory usage
- Loss and accuracy per epoch
- Learning rate schedule
- Gradient norm histograms

Detect stragglers in distributed training - one slow GPU bottlenecks all.

---

## Cloud and Cost Considerations

ImageNet ResNet-50: ~24 GPU-hours on modern hardware. Budget for:

- Hyperparameter search (×10-100)
- Ablation studies
- Multiple seeds for reproducibility

Use spot/preemptible instances with checkpointing for cost savings.

---

## Efficient Convolution Algorithms (Section 9.8)

Goodfellow notes that naive nested-loop convolution is rarely used at scale. Libraries implement **im2col** (unfold patches into columns, matrix multiply) or **Winograd/Fourier** transforms for small kernels. The key insight from Section 9.1 remains: convolution is sparse structured matrix multiplication — exploiting that structure yields orders-of-magnitude speedups over dense FC layers on images.

---

## NumPy: Linear LR Scaling Demo

```python
import numpy as np

def scaled_lr(base_lr, base_batch, new_batch):
    """Goyal et al. linear scaling rule."""
    return base_lr * (new_batch / base_batch)

def warmup_lr(step, warmup_steps, target_lr):
    return target_lr * min(1.0, step / warmup_steps)

base_lr, base_batch = 0.1, 256
for gpus in [1, 2, 4, 8]:
    global_batch = base_batch * gpus
    lr = scaled_lr(base_lr, base_batch, global_batch)
    print(f"GPUs={gpus}  batch={global_batch}  lr={lr:.3f}")

# Warmup schedule (first 5 epochs of 1000 steps each)
target = scaled_lr(0.1, 256, 2048)
warmup = np.array([warmup_lr(s, 500, target) for s in range(600)])
print(f"Step 0 LR: {warmup[0]:.4f}  Step 500 LR: {warmup[500]:.4f}")
```

---

## Key Takeaways

1. **Data parallelism** splits batches across GPUs with gradient synchronization.
2. **Mixed precision** doubles throughput on modern GPUs with minimal accuracy loss.
3. Optimize the **data pipeline** before buying more GPUs.
4. **Linear LR scaling** accompanies large batch training with warmup.
5. **SyncBN** and checkpointing are essential for production-scale CNN training.

---

## Reflection Questions

1. Why is DDP preferred over DataParallel for multi-GPU training?
2. What happens if you increase batch size without scaling learning rate?
3. How does gradient accumulation simulate larger batches?
4. When is model parallelism necessary for CNNs?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 9.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goyal, P., et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. *arXiv*.
- Micikevicius, P., et al. (2017). Mixed precision training. *ICLR*.

---

**Next:** [Section 9.8 - Modern Variants and Transfer Learning](./section-08-modern-variants.md)



