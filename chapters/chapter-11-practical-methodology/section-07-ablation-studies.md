# Section 11.7: Ablation Studies

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 11 (methodology + Street View example)  
> **Prerequisites:** [Section 11.6](./section-06-error-analysis.md); [Section 11.2](./section-02-default-baselines.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

An **ablation study** removes or disables one component at a time to measure its **marginal contribution** to performance. Goodfellow's recommended design process is inherently ablative: establish a baseline, make **one incremental change**, verify improvement via instrumentation, repeat.

Without ablations, you cannot tell whether gains came from batch normalization, data augmentation, a new loss, or random seed luck. Ablation is the scientific method applied to engineering stacks.

---

## Ablation vs. Hyperparameter Search

| Activity | Question answered |
|----------|-------------------|
| **Hyperparameter search** | What setting is best for a fixed architecture? |
| **Ablation** | Is component $A$ necessary at all? |

Ablations hold hyperparameters fixed (or re-tune minimally per variant) and compare **with vs. without** a feature. Search explores continuous knobs; ablation tests **structural choices**.

---

## Goodfellow's Incremental Methodology

Chapter 11 advocates:

1. End-to-end baseline + metrics.
2. Diagnose bottlenecks (train/test error, error analysis).
3. **Single change** per experiment cycle.
4. Log whether the target metric improved.

Each accepted change becomes the new baseline for the next ablation. Street View followed this exactly.

---

## Street View Ablation Narrative

### Ablation A: Independent softmaxes → joint log-likelihood

**Baseline:** $n$ independent softmax heads; confidence = product of marginal probabilities.

**Change:** specialized output layer + **sequence log-likelihood** loss aligned with rejection threshold.

**Measured effect:** better calibration for **coverage** optimization — reject/accept decisions match probabilistic semantics.

**Section:** ablating the *loss/output design* can dominate architecture depth.

### Ablation B: Narrow vs. wide crops

**Baseline:** crops from digit detector bounding boxes.

**Change:** systematically **wider** crops (error analysis finding).

**Measured effect:** ~**+10 percentage points coverage** without retraining detector for weeks.

**Section:** pipeline ablations matter as much as network ablations.

### Ablation C: Model size increase

**Context:** train ≈ test error → underfitting.

**Change:** larger CNN within compute budget.

**Measured effect:** final accuracy/coverage gains after pipeline fixes.

**Section:** scale ablations only after data and objective are correct.

---

## Controlled Comparison Protocol

For fair ablation $\mathcal{A}$ vs. full model $\mathcal{M}$:

$$
\Delta = M(\mathcal{M}) - M(\mathcal{M} \setminus \mathcal{A})
$$
> **Readable form:** Marginal value of component A = metric with A minus metric without A.

**Controls:**
- Same data splits and preprocessing.
- Same training steps or early-stopping rule.
- Same random seeds (or average over seeds).
- Re-tune only the HPs **strongly coupled** to removed part (e.g., if removing dropout, slightly adjust weight decay).

Report **confidence intervals** over seeds when variance is high.

---

## What to Ablate

| Category | Examples |
|----------|----------|
| Architecture | Attention layer, skip connection, depth |
| Regularization | Dropout, weight decay, augmentation |
| Data | Synthetic mix, extra labels, crop policy |
| Optimization | Batch norm, learning rate schedule |
| Ensemble | Single model vs. average of $K$ |

Remove **one** at a time for clean attribution. Removing two simultaneously confounds interpretation.

---

## NumPy: Ablation Table from Experiment Logs

```python
import numpy as np

# Rows: experiments; cols: metrics (coverage, accuracy)
experiments = {
    "baseline_indep_softmax": dict(coverage=0.82, accuracy=0.97),
    "+ joint_loglik":           dict(coverage=0.88, accuracy=0.975),
    "+ wide_crop":              dict(coverage=0.98, accuracy=0.978),
    "+ larger_model":           dict(coverage=0.96, accuracy=0.981),
}

def ablation_deltas(experiments, order):
    prev = None
    for name in order:
        cur = experiments[name]
        if prev is None:
            print(f"{name:28s}  cov={cur['coverage']:.3f}  acc={cur['accuracy']:.3f}  (baseline)")
        else:
            dc = cur["coverage"] - prev["coverage"]
            da = cur["accuracy"] - prev["accuracy"]
            print(f"{name:28s}  cov={cur['coverage']:.3f}  acc={cur['accuracy']:.3f}  "
                  f"(Δcov={dc:+.3f}, Δacc={da:+.3f})")
        prev = cur

order = ["baseline_indep_softmax", "+ joint_loglik", "+ wide_crop", "+ larger_model"]
ablation_deltas(experiments, order)
```

---

## NumPy: Component Removal on Synthetic Stacked Features

Illustrates ablating a feature group in a linear stack:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(1)
n = 1000
x_signal = rng.normal(size=(n, 3))
x_noise = rng.normal(size=(n, 17))
X = np.hstack([x_signal, x_noise])
y = (x_signal.sum(axis=1) > 0).astype(int)

def eval_features(X_sub):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return cross_val_score(clf, X_sub, y, cv=5).mean()

full = eval_features(X)
no_noise = eval_features(X[:, :3])
signal_only_ablated = eval_features(X[:, 3:])  # remove signal block

print(f"Full 20-d:      acc={full:.3f}")
print(f"Signal only:    acc={no_noise:.3f}")
print(f"Noise only:     acc={signal_only_ablated:.3f}")
print(f"Marginal signal Δ ≈ {no_noise - signal_only_ablated:.3f}")
```

If "noise only" is near chance, the noise block is ablatable without hurting — confirms signal features carry the task.

---

## Negative Results Matter

An ablation showing **no effect** is valuable:
- Dropout 0.1 vs. 0.0 identical → simplify training.
- Extra FC layer no gain → save inference cost.

Publish negative ablations in internal reports to prevent teammates from re-discovering dead ends.

---

## Interaction Effects

Sometimes component $A$ helps only with $B$ (e.g., batch norm + high learning rate). Pairwise ablation grid:

| Config | BN | High LR | Val error |
|--------|----|---------|-----------|
| 1 | ✓ | ✓ | low |
| 2 | ✗ | ✓ | high |
| 3 | ✓ | ✗ | medium |
| 4 | ✗ | ✗ | high |

Full $2^k$ grid explodes — prioritize pairs suggested by theory or error analysis.

---

## Common Mistakes

1. **Changing multiple components** — cannot attribute improvement.
2. **No re-baseline** — comparing to week-old numbers after data changed.
3. **Cherry-picking metrics** — ablation hurts accuracy but helps latency; report both if relevant.
4. **Tiny validation sets** — noise swamps $\Delta$; use multiple seeds.
5. **Ablating without re-tuning** — unfair when capacity changes (remove dropout but keep tiny weight decay).

---

## Connections

- **Error analysis finds what to ablate:** [Section 11.6](./section-06-error-analysis.md).
- **HP tuning after structural choice:** [Section 11.4](./section-04-selecting-hyperparameters.md).
- **Reproducible experiment logs:** [Section 11.8](./section-08-reproducibility.md).
- **Lab 11](./lab-11.md) — required ablation in course project.

---

## Key Takeaways

1. Ablation isolates marginal value of each design choice.
2. Goodfellow's methodology *is* sequential ablation with metrics.
3. Street View: loss design, crop policy, and model size were separate ablations.
4. Control splits, seeds, and coupled hyperparameters for fair comparisons.
5. Negative ablations save complexity — document them.

---

## Reflection Questions

1. Why ablate crop width before adding transformer layers to SVHN?
2. How many seeds do you need before claiming $\Delta \text{coverage} = 0.5\%$ is real?
3. When is joint ablation of two components justified?
4. How would you ablate test-time augmentation without retraining?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 11. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goodfellow, I., et al. (2014). Multi-digit Number Recognition from Street View Imagery. [https://arxiv.org/abs/1312.6082](https://arxiv.org/abs/1312.6082)
- Meyes, R., et al. (2019). Ablation Studies in Artificial Neural Networks. (Survey context for modern practice.)

---

**Previous:** [Section 11.6 — Error Analysis](./section-06-error-analysis.md)  
**Next:** [Section 11.8 — Reproducibility](./section-08-reproducibility.md)



