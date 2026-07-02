# Section 11.3: Determining Whether to Gather More Data

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 11.3  
> **Prerequisites:** [Section 11.2](./section-02-default-baselines.md); [Chapter 05 — Bias-Variance](../chapter-05-machine-learning-basics/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Once an end-to-end system exists, novices often try many algorithms. Goodfellow argues it is **often better to gather more data** than to swap learning algorithms — but only after diagnosing *where* performance is limited. The decision tree hinges on **training error** vs. **test error** ([generalization gap](../../GLOSSARY.md#overfitting)).

Data collection costs time, money, and sometimes human effort (medical labels, invasive tests). At web scale, more data is almost always feasible; in medicine, regularization may be the only lever.

---

## Decision Tree: Train Error First

**Step 1 — Is training performance acceptable?**

If **training error is high**, the model is not using existing data. **Do not gather more data yet.**

Instead:
- Increase **capacity** (more layers, more hidden units).
- Tune optimization — especially **learning rate** ([Section 11.4](./section-04-selecting-hyperparameters.md)).
- If large models + careful optimization still fail → **data quality** problem: noisy labels, missing features, wrong inputs. Recollect cleaner or richer data.

**Step 2 — If training error is acceptable, check test error.**

If **test error is also acceptable** → done.

If **test error is much worse than training error** → [overfitting](../../GLOSSARY.md#overfitting). **Gathering more data is one of the most effective fixes**, weighed against:
- Cost and feasibility of new data.
- Cost of alternatives (stronger [regularization](../../GLOSSARY.md#regularization), smaller model).
- Expected data needed for meaningful improvement.

If the train–test gap remains unacceptable after tuning regularization → gather more data.

---

## When More Data Helps Less

If both train and test error are high and similar → **[underfitting](../../GLOSSARY.md#underfitting)** or label noise, not a data-volume issue alone.

If the model already fits training data perfectly but test error plateaus even as data grows → diminishing returns; improve the algorithm, features, or task definition.

At some point, improving the learning algorithm itself becomes **research**, not routine engineering.

---

## Learning Curves

Plot **generalization error** (or validation error) vs. **training set size** — extrapolate to estimate how much new data is needed (Goodfellow references Figure 5.4 in Chapter 5).

$$
\text{Error}(n) \approx \text{bias}^2 + \frac{\text{variance}}{n} + \text{noise}
$$
> **Readable form:** Error decreases with more data $n$ when variance dominates; noise (Bayes error) sets a floor.

**Practical sampling:** add data on a **logarithmic scale** — e.g., double dataset size between experiments. Adding 1% more examples rarely moves metrics noticeably.

---

## NumPy: Simulating Learning Curves

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
n_full = 2000
X_full = rng.uniform(-1, 1, size=(n_full, 1))
y_full = np.sin(3 * X_full.ravel()) + 0.3 * rng.normal(size=n_full)

sizes = [25, 50, 100, 200, 400, 800, 1600]
train_errs, val_errs = [], []

for n in sizes:
    idx = rng.choice(n_full, size=n, replace=False)
    X, y = X_full[idx], y_full[idx]
    # High-capacity model prone to overfit on small n
    model = make_pipeline(PolynomialFeatures(12), Ridge(alpha=1e-3))
    model.fit(X, y)
    pred_tr = model.predict(X)
    pred_va = model.predict(X_full)  # full set as proxy validation
    train_errs.append(np.mean((pred_tr - y) ** 2))
    val_errs.append(np.mean((pred_va - y_full) ** 2))

for n, tr, va in zip(sizes, train_errs, val_errs):
    gap = va - tr
    print(f"n={n:4d}  train_mse={tr:.4f}  val_mse={va:.4f}  gap={gap:.4f}")
```

Interpretation:
- **Large gap, train low** → more data or regularization.
- **Both high** → more capacity or better features.
- **Val flat as $n$ grows** → near Bayes/noise floor or need algorithm change.

---

## NumPy: Estimating Marginal Value of New Data

```python
def extrapolate_log_slope(sizes, val_errors):
    """Fit log(n) vs error to rough-slope new data needs."""
    log_n = np.log10(np.array(sizes, dtype=float))
    errs = np.array(val_errors)
    # Linear fit in log-space (crude extrapolation)
    A = np.vstack([log_n, np.ones_like(log_n)]).T
    slope, intercept = np.linalg.lstsq(A, errs, rcond=None)[0]
    return slope, intercept

slope, intercept = extrapolate_log_slope(sizes, val_errs)
target = 0.15  # desired val MSE
if slope < 0:
    n_needed = 10 ** ((target - intercept) / slope)
    print(f"Rough estimate: need ~{int(n_needed)} examples for val MSE {target}")
else:
    print("Validation error not decreasing with n — more data may not help")
```

Treat extrapolation as a **budget hint**, not a guarantee.

---

## Worked Example: Street View Scale

Street View transcription succeeded partly because **tens of millions of labeled examples** were available. Train and test error were nearly identical — suggesting underfitting or data pipeline issues rather than classical overfitting. The team fixed **cropping** (data pipeline) rather than only adding labels ([Section 11.6](./section-06-error-analysis.md)).

Contrast:
- **Internet-scale object recognition:** gather more data — default answer.
- **Rare disease imaging:** data scarce → regularization, augmentation ([Chapter 07](../chapter-07-regularization/section-03-dataset-augmentation.md)), transfer learning.

---

## Alternatives When Data Is Expensive

| Symptom | Try before expensive labeling |
|---------|------------------------------|
| Train–test gap | Dropout, weight decay, early stopping, augmentation |
| Train error high | Bigger model, better optimizer, debug pipeline |
| Label noise | Cleaner subset, relabel worst errors |
| Missing modes | Targeted collection of failure cases |

**Active learning** (not in Goodfellow 11.3 but common practice): label examples the model is uncertain about — improves data efficiency.

---

## Cost–Benefit Framework

Goodfellow frames the gather-more-data decision as an economic trade:

$$
\text{Gather data if } \mathbb{E}[\Delta \text{error}] \times V > C_{\text{label}} + C_{\text{delay}}
$$
> **Readable form:** Collect more labels only when expected error reduction (times business value) exceeds labeling cost plus project delay.

**Variables to estimate:**
- **$V$** — value of 1% accuracy on the target metric (revenue, safety incidents avoided).
- **$C_{\text{label}}$** — dollars and calendar time per thousand labels.
- **$\mathbb{E}[\Delta \text{error}]$** — from learning-curve slope at current $n$.

At **internet scale** (millions of users), $C_{\text{label}}$ for click labels is tiny relative to $V$ — gather data. In **clinical trials**, $C_{\text{label}}$ dominates — regularize and transfer first.

---

## Industry vs. Research Defaults

| Setting | Training set | Default when test ≫ train |
|---------|--------------|---------------------------|
| Kaggle / benchmark | Fixed by organizer | Algorithm + regularization |
| Startup product | Growing | Label targeted failure modes |
| Big-tech vision | Billions of weak labels | Almost always more data |
| Scientific lab | Months per cohort | Model capacity + sharing priors |

Research papers cannot add benchmark data — improvements must be algorithmic. Product teams often under-invest in data because engineering culture rewards architecture papers.

---

## Diagnostic Checklist Before Labeling Budget

| # | Question | If "no" → |
|---|----------|-----------|
| 1 | Can model overfit 100 training examples? | Debug ([Section 11.5](./section-05-debugging-strategies.md)) |
| 2 | Is train error near target? | Increase capacity / tune LR |
| 3 | Is val error tracked on fixed split? | Fix instrumentation |
| 4 | Did learning curve show val still dropping with $n$? | More data promising |
| 5 | Are failures clustered in one slice? | Targeted collection beats uniform scale |

---

## Common Mistakes

1. **Collecting data while training error is high** — wastes labeling budget; model cannot memorize what it has.
2. **Linear data additions** — adding 100 examples to a 1M set and expecting a signal.
3. **Ignoring train/test gap** — tuning architecture when the fix is regularization or data.
4. **No learning curve experiments** — guessing data needs without measurement.
5. **Test set contamination** — repeatedly evaluating on test while deciding to gather data.

---

## Connections

- **Bias-variance tradeoff:** [Chapter 05](../chapter-05-machine-learning-basics/README.md).
- **Augmentation as cheap data:** [Section 7.3](../chapter-07-regularization/section-03-dataset-augmentation.md).
- **Hyperparameter tuning when data is fixed:** [Section 11.4](./section-04-selecting-hyperparameters.md).
- **Error analysis to find what data to collect:** [Section 11.6](./section-06-error-analysis.md).

---

## Key Takeaways

1. High training error → fix model/optimization/data quality before collecting more labels.
2. High test error with low training error → overfitting; more data often helps most.
3. Plot learning curves on logarithmic data sizes; extrapolate cautiously.
4. Context matters — web-scale vs. medical constraints invert the default answer.
5. When data is impossible to scale, algorithm and regularization improvements dominate.

---

## Reflection Questions

1. Your model has 99% train accuracy and 70% test accuracy on a balanced task. What is your first action?
2. Validation error stops improving after doubling data from 10k to 20k. What next?
3. Why does Goodfellow recommend logarithmic steps in training set size?
4. How does label noise mimic a need for "more data" when the real fix is cleaner labels?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapters 5.4, 11.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Ng, A. (2015). Structuring Machine Learning Projects — learning curves and data-centric AI themes.

---

**Previous:** [Section 11.2 — Default Baselines](./section-02-default-baselines.md)  
**Next:** [Section 11.4 — Selecting Hyperparameters](./section-04-selecting-hyperparameters.md)
