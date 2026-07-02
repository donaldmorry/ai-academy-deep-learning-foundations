# Section 11.6: Error Analysis

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapters 11.5–11.6 (Street View case study)  
> **Prerequisites:** [Section 11.5](./section-05-debugging-strategies.md); [Section 11.1](./section-01-performance-metrics.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Error analysis** is the disciplined study of *where* and *why* a model fails — not just how high the error rate is. Goodfellow embeds it in the practical loop: instrument the system, diagnose underfitting vs. overfitting vs. data defects, then make **incremental changes** guided by evidence.

Chapter 11.6 walks through the **Street View House Numbers (SVHN) transcription** pipeline end-to-end. This section uses that example as the template for confusion matrices, confidence-sorted failures, failure clustering, and deciding whether to fix data, features, or models.

---

## The Street View System (Context)

**Goal:** transcribe address numbers from photos so Google Maps can place buildings correctly. Wrong addresses degrade the map — **accuracy** has a high bar (human level: **98%**). The system may **reject** uncertain inputs; optimizing **coverage** at fixed accuracy was the main project lever ([Section 11.1](./section-01-performance-metrics.md)).

**Pipeline stages:**
1. Street View cars collect images + GPS.
2. A detector finds house number regions.
3. Images are **cropped** to number patches.
4. A CNN transcribes digits to a string.
5. Low-confidence predictions defer to human operators.

Error analysis must span the **full pipeline**, not only the CNN.

---

## Step 1: Define Metrics Before Analysis

Street View choices:
- **Hard floor:** 98% transcription accuracy (when the model answers).
- **Optimize:** coverage — fraction of photos auto-transcribed.

Rejection rule: transcribe only if sequence probability exceeds threshold $t$:

$$
p(y \mid \mathbf{x}) = \exp\left(\sum_{j} \log p(y_j \mid \mathbf{x}, y_{<j})\right)
$$
> **Readable form:** Sequence score = product of per-character probabilities (equivalently, sum of log-probs).

Early baselines multiplied independent softmax outputs — ad-hoc. Replacing this with principled **log-likelihood** improved rejection and coverage.

---

## Step 2: Establish and Instrument the Baseline

First baseline ([Section 11.2](./section-02-default-baselines.md)):
- CNN + ReLUs.
- $n$ **independent softmax** classifiers (one per character slot).

Instrument **train and test error** separately. Street View had tens of millions of labels — train and test error were **nearly identical**, suggesting:
- Not classical overfitting.
- **Underfitting** and/or **data pipeline bugs**.

When errors are similar on train and test, gathering more data is not the first lever — inspect failures.

---

## Step 3: Visualize Worst Mistakes (Confidence-Sorted)

Sort **incorrect training predictions** by model confidence (highest first). In SVHN, the top errors were not random noise — crops **omitted digits**:

- True label "1849", crop shows only "849".
- Model confidently predicts wrong string; true label gets tiny probability.

**Diagnosis:** upstream **detection/cropping** defect, not transcription capacity.

**Decision:** widen crop margins relative to detector boxes — **+10 percentage points coverage** in one change. Alternative (weeks improving detector mAP) was deferred.

This is error analysis converting a vague "underfitting" story into a **targeted data geometry fix**.

---

## Confusion Matrices for Per-Digit Errors

For fixed-length or per-position classification, build a **confusion matrix** $C_{ij}$: count of true class $i$ predicted as $j$.

$$
\text{Accuracy}_\text{char} = \frac{\sum_i C_{ii}}{\sum_{i,j} C_{ij}}
$$
> **Readable form:** Per-character accuracy = correct entries on diagonal divided by total predictions.

Off-diagonal mass reveals systematic confusions (3↔8, 1↔7) vs. random noise.

```python
import numpy as np

def confusion_matrix(y_true, y_pred, n_classes=10):
    C = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        C[t, p] += 1
    return C

def top_confusions(C, k=5):
    pairs = []
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            if i != j and C[i, j] > 0:
                pairs.append((C[i, j], i, j))
    pairs.sort(reverse=True)
    return pairs[:k]

# Simulated per-digit errors on SVHN-like task
rng = np.random.default_rng(0)
y_true = rng.integers(0, 10, size=5000)
y_pred = y_true.copy()
# Inject structured errors: 1->7, 3->8
flip = rng.random(5000) < 0.05
y_pred[flip & (y_true == 1)] = 7
y_pred[flip & (y_true == 3)] = 8
C = confusion_matrix(y_true, y_pred)
print("Top confusions:", top_confusions(C))
print(f"Per-digit accuracy: {np.trace(C) / C.sum():.3f}")
```

---

## Failure Clustering

Group errors by **metadata** or **input properties**:

| Cluster feature | Street View example |
|-----------------|---------------------|
| Crop aspect ratio | Too-narrow crops → missing digits |
| Blur / glare | Low contrast digits |
| Sequence length | Variable-length addresses |
| Geography / font | Rare styles |

Clustering turns a flat error rate into a **prioritized fix list**. If 60% of errors share one cluster, fix that cluster before tuning learning rate.

```python
def cluster_failure_rates(meta, y_true, y_pred):
    """meta: array of string cluster ids per example."""
    clusters = np.unique(meta)
    rows = []
    for c in clusters:
        mask = meta == c
        err = (y_true[mask] != y_pred[mask]).mean()
        rows.append((c, mask.sum(), err))
    return sorted(rows, key=lambda x: -x[2])

meta = np.where(rng.random(5000) < 0.2, "narrow_crop", "normal")
# Inject higher error on narrow_crop
bad = (meta == "narrow_crop") & (rng.random(5000) < 0.4)
y_pred[bad] = rng.integers(0, 10, size=bad.sum())
for row in cluster_failure_rates(meta, y_true, y_pred):
    print(f"cluster={row[0]:12s}  n={row[1]:4d}  err={row[2]:.3f}")
```

---

## Saliency and Spatial Errors (Vision)

For cropping bugs, **saliency maps** (gradient of class score w.r.t. input pixels) highlight which pixels drove the prediction. If saliency mass lies **outside** the visible digit region, the model may be exploiting background — or the digit is simply missing from the crop.

Error analysis loop:
1. High-confidence mistake.
2. Visualize crop + saliency.
3. Check if label digit is fully visible.

Modern tools (Grad-CAM, integrated gradients) extend this; the Street View team needed only visual inspection of crops.

---

## Coverage–Accuracy Tradeoff Analysis

Sweep rejection threshold $t$; plot **coverage** vs. **accuracy** on validation data:

```python
def coverage_accuracy_curve(probs_correct, conf_wrong, thresholds):
    """probs_correct: model prob on correct class when wrong."""
    # Simplified: conf = 1 - prob_correct on mistakes; max prob on correct
    results = []
    for t in thresholds:
        answered = conf_wrong >= t  # placeholder logic
        cov = answered.mean()
        # In practice: answered = (max_prob >= t)
        acc = 1.0 - (conf_wrong[answered] > 0.5).mean() if cov > 0 else 0
        results.append((t, cov, acc))
    return results

thresholds = np.linspace(0.5, 0.99, 20)
# Street View: lower t as model improves → higher coverage at 98% acc
```

Operational goal: push the curve **up and right** — more coverage at the same accuracy.

---

## Iterative Refinement Timeline (SVHN)

| Phase | Finding | Action |
|-------|---------|--------|
| Baseline | Low coverage, ad-hoc confidence | Joint log-likelihood output |
| Train ≈ test | Not overfitting | Error analysis, not more data first |
| Worst errors | Tight crops | Widen crop region (+10% coverage) |
| Final gap | Underfitting | Larger model within compute budget |
| Polish | Hyperparameters | Tune capacity vs. cost |

---

## Common Mistakes

1. **Analyzing only final metric** — without clustering or visuals.
2. **Fixing transcription when detection fails** — wrong subsystem.
3. **Random sample of errors** — misses high-confidence systematic bugs.
4. **No per-component baselines** — cannot attribute error to crop vs. OCR.
5. **Threshold tuning on test set** — optimistic coverage reports.

---

## Connections

- **Debugging tactics:** [Section 11.5](./section-05-debugging-strategies.md).
- **Ablation of pipeline fixes:** [Section 11.7](./section-07-ablation-studies.md).
- **Metrics:** [Section 11.1](./section-01-performance-metrics.md).
- **CNN applications:** [Chapter 09](../chapter-09-convolutional-networks/README.md).

---

## Key Takeaways

1. Error analysis links metrics to concrete fixes — crops, labels, thresholds, capacity.
2. Sort failures by confidence to surface pipeline bugs fast.
3. Confusion matrices and clusters prioritize which error modes matter.
4. Street View shows a data-geometry fix can beat weeks of model tuning.
5. Full-pipeline instrumentation beats optimizing isolated components in a vacuum.

---

## Reflection Questions

1. How would you verify that widening crops did not hurt detector precision?
2. What clusters would you define for a medical image classifier?
3. Why analyze **training** set mistakes when deployment cares about test?
4. When does saliency mislead (e.g., adversarial sensitivity)?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 11.5–11.6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goodfellow, I., et al. (2014). Multi-digit Number Recognition from Street View Imagery. [https://arxiv.org/abs/1312.6082](https://arxiv.org/abs/1312.6082)
- Netzer, Y., et al. (2011). Reading Digits in Natural Images with Unsupervised Feature Learning (SVHN).

---

**Previous:** [Section 11.5 — Debugging Strategies](./section-05-debugging-strategies.md)  
**Next:** [Section 11.7 — Ablation Studies](./section-07-ablation-studies.md)
