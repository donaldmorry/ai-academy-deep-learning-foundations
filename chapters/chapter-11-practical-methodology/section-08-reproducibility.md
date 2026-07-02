# Section 11.8: Reproducibility

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 11 (methodology) + engineering best practices  
> **Prerequisites:** [Section 11.7](./section-07-ablation-studies.md); [Course 1, Chapter 07](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Goodfellow's methodology depends on **instrumentation**: measure train/test performance, diagnose bottlenecks, apply incremental changes, verify progress. That loop fails without **reproducibility** — the ability to re-run an experiment and obtain comparable results, and to document *exactly* what was run.

Reproducibility spans random seeds, data versioning, code commits, hyperparameters, hardware, and logging. It is not academic pedantry; it is how teams avoid "the model worked on my machine last Tuesday" during Street-View-scale projects.

---

## What Chapter 11 Implies

The practical process requires:

1. **Fixed goals and metrics** before changes ([Section 11.1](./section-01-performance-metrics.md)).
2. **End-to-end pipelines** that can be re-executed.
3. **Diagnosis** from logged train vs. test curves ([Section 11.3](./section-03-determining-whether-to-gather-more-data.md)).
4. **Incremental changes** with evidence ([Section 11.7](./section-07-ablation-studies.md)).

Each step assumes experiments are **comparable over time**. Debugging strategies ([Section 11.5](./section-05-debugging-strategies.md)) also assume you can replay the failing configuration.

---

## Sources of Non-Reproducibility

| Source | Symptom |
|--------|---------|
| Unseeded RNG | Different weights, different metrics |
| Data order / shuffling | Different minibatch sequences |
| Non-deterministic GPU ops | cudnn benchmark, atomic adds |
| Floating point | Small drift amplified over depth |
| Code drift | Uncommitted local changes |
| Data drift | Re-downloaded dataset, new labels |
| Hidden HPs | Default Adam $\beta$ changed between versions |

Deep learning is **stochastic** — reproducibility means controlling variance, not eliminating every bit difference.

---

## Random Seeds

Set seeds for Python, NumPy, and the framework **at process start**:

```python
import os
import random
import numpy as np

def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

seed_everything(42)
```

**Multi-seed reporting:** run $K$ seeds for final claims; report mean ± std of validation metric. Single-seed SOTA is fragile.

---

## Data Versioning

Training sets change when:
- New labels arrive.
- Bug fixes relabel examples (SVHN crop fixes).
- Splits are reshuffled.

**Practice:**
- Hash files or use DVC / lakeFS / snapshot IDs.
- Store `train_idx.npy`, `val_idx.npy` with the experiment.
- Record dataset name + version string in every log.

```python
import hashlib
import numpy as np

def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

# Example: fingerprint split indices
idx = np.load("splits/val_idx_v3.npy")
print("split hash:", hashlib.sha256(idx.tobytes()).hexdigest()[:16])
```

---

## Experiment Configuration Logs

Minimum metadata per run (aligns with [MLOps](../../GLOSSARY.md#mlops) practice):

| Field | Example |
|-------|---------|
| `git_commit` | `a1b2c3d` |
| `command` | `python train.py --lr 1e-3` |
| `metrics` | `val_acc`, `val_coverage` |
| `hyperparameters` | full JSON |
| `seed` | 42 |
| `data_version` | `svhn_v2_wide_crop` |
| `hardware` | `A100-40GB` |
| `library_versions` | `torch==2.2.0` |
| `duration` | wall-clock seconds |

```python
import json
import time
import subprocess
import sys
import platform

def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"

def log_experiment(config: dict, metrics: dict, path="runs/exp.jsonl"):
    record = {
        "timestamp": time.time(),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config": config,
        "metrics": metrics,
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

log_experiment(
    config=dict(seed=42, lr=1e-3, model="cnn_v3", data="svhn_v2"),
    metrics=dict(val_accuracy=0.981, val_coverage=0.96, epoch=40),
)
```

---

## Hyperparameter Search Reproducibility

For [random search](./section-04-selecting-hyperparameters.md), log the **full sampled config** per trial and the trial index. Store:

$$
\lambda^{(t)} \sim p(\lambda), \quad L^{(t)} = \text{val\_error}(\lambda^{(t)})
$$
> **Readable form:** Trial $t$ uses hyperparameters $\lambda^{(t)}$ drawn from search distribution; record validation error.

Without trial logs, you cannot reproduce the "best" run or audit search bias.

---

## Software and Environment

**Pin dependencies** (`requirements.txt`, `conda-lock`, Docker image digest).

**Separate train vs. eval code paths** — document `model.eval()`, `torch.no_grad()`, dropout off.

**Export models** with ONNX ([GLOSSARY](../../GLOSSARY.md#onnx-open-neural-network-exchange)) or `state_dict` + architecture config for inference replay.

Container images freeze OS + CUDA + cuDNN — critical when debugging numeric drift.

---

## Determinism vs. Performance

Full GPU determinism can cost **10–30% throughput**. Common compromise:

- **Development:** deterministic mode for debugging.
- **Production training:** benchmark mode, multi-seed aggregation.
- **Final submission:** fix seed set, report variance.

Document which mode produced published numbers.

---

## Reproducible Evaluation Protocol

Match Goodfellow's warning about **evaluation bugs**:

1. Same preprocessing on val/test as declared in config.
2. Fixed threshold $t$ chosen on validation only.
3. Test set evaluated **once** per study (or hold nested test).
4. Save predictions for error analysis replay ([Section 11.6](./section-06-error-analysis.md)).

```python
def evaluate_checkpoint(model, loader, threshold=0.9):
    preds, labels, probs = [], [], []
    for x, y in loader:
        p = model.predict_proba(x)  # placeholder API
        preds.append(p >= threshold)
        probs.append(p)
        labels.append(y)
    # Save for reproducible error analysis
    np.savez("eval_cache.npz",
             preds=np.concatenate(preds),
             labels=np.concatenate(labels),
             probs=np.concatenate(probs))
```

---

## Worked Example: Street View Experiment Record

A reproducible SVHN milestone entry might read:

- **Objective:** coverage @ 98% accuracy.
- **Change:** wide crop ablation ([Section 11.7](./section-07-ablation-studies.md)).
- **Data:** `maps_numbers_v4`, split hash `c4a91f…`.
- **Model:** `cnn_seq_ll_v2`, commit `f09e2a1`.
- **HPs:** `lr=1e-3`, `dropout=0.2`, 40 epochs.
- **Result:** coverage 0.98, accuracy 0.978 on val.
- **Artifacts:** `eval_cache.npz`, training curves CSV.

Another engineer can diff metrics after replaying `f09e2a1`.

---

## Common Mistakes

1. **Logging accuracy only** — cannot replay coverage threshold analysis.
2. **Mutable "latest" data symlink** — old runs become uninterpretable.
3. **Notebook-only workflows** — execution order not guaranteed.
4. **Unrecorded manual tweaks** — learning rate changed mid-run.
5. **Single seed publication** — luck mistaken for methodology.

---

## Connections

- **Operational ML:** [Course 1, Chapter 07](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md).
- **Ablation requires baselines:** [Section 11.7](./section-07-ablation-studies.md).
- **Lab 11 report:** [lab-11.md](./section-lab-11-practical-methodology.md).
- **Scientific methodology:** [Course 2, Chapter 01](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-01-introduction/README.md).

---

## Key Takeaways

1. Instrumentation from Chapter 11 requires logged, replayable experiments.
2. Seed data, code, hyperparameters, and environment together.
3. Report multi-seed variance for stochastic training.
4. Separate validation (tuning) from test (final) with frozen protocols.
5. Reproducibility is a team interface — not solo convenience.

---

## Reflection Questions

1. Which SVHN result is meaningless without the data version: +10% coverage or +0.1% accuracy?
2. When is cudnn.benchmark acceptable despite nondeterminism?
3. What belongs in git vs. an experiment tracking database?
4. How would you reproduce error analysis months after a model shipped?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 11. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Pineau, J., et al. (2021). Improving Reproducibility in Machine Learning Research. [https://arxiv.org/abs/2003.12206](https://arxiv.org/abs/2003.12206)
- Sculley, D., et al. (2015). Hidden Technical Debt in Machine Learning Systems.
- Course 1 — [Chapter 07: Operationalizing Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)

---

**Previous:** [Section 11.7 — Ablation Studies](./section-07-ablation-studies.md)  
**Next:** [Chapter 12 — Applications](../chapter-12-applications/README.md)



