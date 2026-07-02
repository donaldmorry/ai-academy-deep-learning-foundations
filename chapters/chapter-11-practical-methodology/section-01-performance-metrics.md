# Section 11.1: Performance Metrics

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 11.1  
> **Prerequisites:** [Chapter 10 — Sequence Modeling](../chapter-10-sequence-modeling/README.md); [Course 1, Chapter 07](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Performance metrics** are the compass for every experiment. Goodfellow's practical methodology begins by determining goals: which error metric to use, and what target value is realistic. The metric you optimize during development may differ from the **cost function** used to train the model — training minimizes cross-entropy, but deployment may care about recall, coverage, or dollar cost of mistakes.

Three constraints shape what "good" means:

1. **Bayes error** — the irreducible minimum error even with infinite data and the true distribution.
2. **Finite training data** — you cannot beat the Bayes error without enough examples.
3. **Business or scientific goals** — a medical screen needs high recall; a map transcription system needs high accuracy *and* high coverage.

Without clearly defined metrics, you cannot tell whether a change helps or hurts.

---

## Bayes Error and Realistic Targets

**Bayes error** is the best error rate achievable in principle. Inputs may lack complete information about the output, or the process may be intrinsically stochastic. In practice:

- **Academic benchmarks:** compare to published results on fixed datasets.
- **Production systems:** compare to safety, cost, or user-experience thresholds.

For the Street View address-number transcription system (Goodfellow et al., 2014), human operators achieve **98% accuracy**. The project targeted human-level accuracy while maintaining **95% coverage** — the fraction of photos the model attempts to transcribe rather than deferring to a human.

---

## Accuracy and When It Fails

**Accuracy** is the fraction of correct predictions. Equivalently, **error rate** is $1 - \text{accuracy}$. It is appropriate when classes are balanced and all mistakes cost equally.

For **rare-event detection** (e.g., one case per million), a classifier that always predicts "negative" achieves 99.9999% accuracy but is useless. Accuracy is a poor metric when the positive class is rare or when mistake costs are asymmetric.

---

## Precision, Recall, and the F-Score

For binary detection of rare events, use **precision** and **recall**:

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}
$$
> **Readable form:** Precision = fraction of positive predictions that were correct. Recall = fraction of true positives that were found.

- **Precision** answers: "When the model says yes, how often is it right?"
- **Recall** answers: "Of all real positives, how many did we catch?"

A detector that never reports disease has perfect precision, zero recall. One that reports everyone has perfect recall, precision equal to disease prevalence.

**PR curve:** plot precision vs. recall as you vary the decision threshold on model score $\hat{y} = P(y=1 \mid \mathbf{x})$.

To summarize with one number, use the **F-score** (harmonic mean):

$$
F = \frac{2pr}{p + r}
$$
> **Readable form:** F-score balances precision $p$ and recall $r$; both must be high for a high F-score.

Alternatively, report **area under the PR curve (AUC-PR)** — especially informative under class imbalance.

---

## Cost-Sensitive Metrics

When one mistake type is worse than another, optimize **total cost** rather than raw error rate.

**Example — spam detection:**
- False positive (block legitimate email): high cost.
- False negative (spam in inbox): lower cost.

Assign costs $C_{FP}$ and $C_{FN}$; minimize expected cost per message. This generalizes to multi-class problems with a cost matrix.

---

## Coverage and Selective Prediction

Some systems may **refuse to decide** when confidence is low — useful when errors are harmful and humans can take over.

**Coverage** is the fraction of examples for which the system produces a prediction:

$$
\text{Coverage} = \frac{\text{\# examples with a prediction}}{\text{\# total examples}}
$$
> **Readable form:** Coverage = share of inputs the model actually answers (vs. deferring).

You can always get 100% accuracy by answering nothing (0% coverage). Street View optimized coverage while holding accuracy at 98%: lower the confidence threshold $t$ on $p(y \mid \mathbf{x})$ only when the model is reliable enough.

---

## Metrics Beyond Classification

| Domain | Metric | What it measures |
|--------|--------|------------------|
| Regression | [MSE](../../GLOSSARY.md#mse-mean-squared-error), [MAE](../../GLOSSARY.md#mae-mean-absolute-error) | Average prediction error |
| Language modeling | Perplexity | Effective vocabulary size per token |
| Machine translation | [BLEU](../../GLOSSARY.md#bleu-score) | N-gram overlap with reference |
| Generation (preview) | FID | Distribution distance in feature space ([Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)) |

**Perplexity** for a sequence model:

$$
\text{PP} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log p(x_i)\right)
$$
> **Readable form:** Perplexity = exponentiated average negative log-probability per token; lower is better.

---

## NumPy: Computing Classification Metrics

```python
import numpy as np

def confusion_counts(y_true, y_pred):
    """y_true, y_pred: integer class labels 0/1."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    return tp, fp, fn, tn

def precision_recall_f1(y_true, y_pred):
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return precision, recall, f1

def pr_curve(y_true, scores):
    """scores: P(y=1|x) for each example."""
    thresholds = np.linspace(0, 1, 101)
    precisions, recalls = [], []
    for t in thresholds:
        y_pred = (scores >= t).astype(int)
        p, r, _ = precision_recall_f1(y_true, y_pred)
        precisions.append(p)
        recalls.append(r)
    return np.array(recalls), np.array(precisions)

def coverage_and_accuracy(y_true, y_pred, answered_mask):
    """answered_mask: True where model chose to predict."""
    cov = answered_mask.mean()
    acc = (y_pred[answered_mask] == y_true[answered_mask]).mean() if cov > 0 else 0.0
    return cov, acc

# Rare disease: 1 in 1,000,000 positive
rng = np.random.default_rng(0)
n = 1_000_000
y_true = (rng.random(n) < 1e-6).astype(int)
y_pred = np.zeros(n, dtype=int)  # always negative
print(f"Accuracy: {(y_pred == y_true).mean():.6f}")  # misleadingly high
p, r, f1 = precision_recall_f1(y_true, y_pred)
print(f"Precision={p:.3f}, Recall={r:.3f}, F1={f1:.3f}")  # recall = 0
```

---

## Worked Example: Street View Metric Design

1. **Business goal:** accurate Google Maps addresses — wrong transcriptions degrade the product.
2. **Primary constraint:** 98% accuracy (human level).
3. **Optimizable lever:** **coverage** — as the CNN improved, lower the rejection threshold so more photos are auto-transcribed.
4. **Training vs. deployment:** train with sequence log-likelihood; evaluate accuracy and coverage on held-out street photos.

This ordering — fix the non-negotiable metric (accuracy), then maximize the operational metric (coverage) — is typical when one metric has a hard floor.

---

## Choosing Your Metric: Decision Checklist

| Question | If yes → consider |
|----------|-------------------|
| Classes heavily imbalanced? | Precision, recall, F1, AUC-PR |
| False positives cost more than false negatives (or vice versa)? | Weighted cost, custom loss |
| System can abstain? | Coverage + accuracy at fixed coverage |
| Ranking quality matters? | AUC-ROC, average precision |
| Generating text? | BLEU, perplexity (task-dependent) |
| Balanced classes, equal costs? | Accuracy / error rate |

Define the metric **before** changing architectures or collecting data.

---

## Common Mistakes

1. **Optimizing training loss alone** — low cross-entropy does not guarantee good F1 or coverage.
2. **Using accuracy on imbalanced data** — masks failure to detect rare events.
3. **Tuning threshold on the test set** — inflate reported performance; use validation for thresholds.
4. **Ignoring abstention** — reporting accuracy only on "easy" examples the model already answers.
5. **No target value** — "improve the model" without a numeric goal wastes engineering time.

---

## Connections

- **Training objectives:** [Chapter 05 — Machine Learning Basics](../chapter-05-machine-learning-basics/README.md) links loss functions to probabilistic models.
- **Imbalanced classification:** [Course 1, Chapter 04](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-04-text-classification/README.md) uses precision-oriented baselines.
- **Full Street View case study:** [Section 11.6](./section-06-error-analysis.md).
- **Operational deployment:** [Course 1, Chapter 07](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md).

---

## Key Takeaways

1. Choose metrics driven by the problem — not by what is easiest to log.
2. Bayes error and data limits set the ceiling; business goals set the floor you must hit.
3. Accuracy fails for rare events; precision/recall/F1 and PR curves address imbalance.
4. **Coverage** trades abstention for reliability when errors are costly.
5. Training loss and evaluation metric often differ — align them consciously.

---

## Reflection Questions

1. Why does a spam filter care more about false positives than false negatives?
2. How would you set a confidence threshold to achieve 95% coverage if you only have validation data?
3. When is perplexity preferable to BLEU for evaluating a language model?
4. For fraud detection with 0.1% positive rate, which metric would you report to stakeholders and why?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 11.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goodfellow, I., et al. (2014). Multi-digit Number Recognition from Street View Imagery using Deep Convolutional Neural Networks. [https://arxiv.org/abs/1312.6082](https://arxiv.org/abs/1312.6082)
- Ng, A. (2015). Structuring Machine Learning Projects (course notes influencing Chapter 11).

---

**Next:** [Section 11.2 — Default Baselines](./section-02-default-baselines.md)
