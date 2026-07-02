# Section 11.2: Default Baselines

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 11.2  
> **Prerequisites:** [Section 11.1](./section-01-performance-metrics.md); [Chapter 09 — Convolutional Networks](../chapter-09-convolutional-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

After choosing [performance metrics](./section-01-performance-metrics.md), the next step is to establish a **reasonable end-to-end baseline** as fast as possible. Goodfellow's central claim: a correct application of a commonplace algorithm beats a sloppy application of an obscure one. Baselines answer: "How much does complexity buy us?"

The baseline is not the final model — it is the reference point for every incremental improvement. Street View transcription began with a simple CNN and only added sophistication when measurements justified it ([Section 11.6](./section-06-error-analysis.md)).

---

## Start Simple: When Not to Use Deep Learning

If the problem might be solved by choosing a few linear weights correctly, begin with a **statistical model** — [logistic regression](../../GLOSSARY.md#linear-regression) or linear SVM on engineered features.

**Signals you need deep learning:**
- "AI-complete" structure: object recognition, speech, machine translation.
- Raw high-dimensional inputs (images, audio waveforms, long text).
- Topological structure in inputs (spatial grids → CNNs; sequences → RNNs).

**Rule:** If a linear baseline is within a few points of your target metric, extra depth may not be worth the cost.

---

## Choosing the Model Family

| Data structure | Default architecture | Activation |
|----------------|---------------------|------------|
| Fixed-size vectors, supervised | Feedforward (fully connected) | ReLU family |
| Images / spatial grids | [Convolutional network](../chapter-09-convolutional-networks/README.md) | ReLU, Leaky ReLU, maxout |
| Sequences (input or output) | Gated RNN ([LSTM](../../GLOSSARY.md#lstm-long-short-term-memory), GRU) | Sigmoid/tanh in gates |
| Very small labeled set | Consider [transfer learning](../../GLOSSARY.md#transfer-learning) | Pretrained backbone |

Piecewise-linear units (ReLU and variants) are the default nonlinearity for feedforward and convolutional baselines.

---

## Optimization Defaults

**Primary optimizers:**
- [SGD](../../GLOSSARY.md#stochastic-gradient-descent-sgd) with momentum and decaying learning rate (linear decay to a floor, exponential decay, or reduce-on-plateau).
- **Adam** — strong alternative when you want fewer manual learning-rate schedules.

**Learning rate** is the single most important [hyperparameter](./section-04-selecting-hyperparameters.md) — tune it first if time is limited.

**Batch normalization** can dramatically improve optimization, especially for CNNs and sigmoid-heavy nets. Omit from the very first baseline if you want minimal complexity; add quickly if optimization struggles.

---

## Regularization from Day One

Unless the training set has tens of millions of examples:

| Technique | Role |
|-----------|------|
| [Early stopping](../../GLOSSARY.md#early-stopping) | Stop when validation error rises — use almost universally |
| [Dropout](../../GLOSSARY.md#dropout) | Easy, compatible with most architectures |
| Batch normalization | Sometimes reduces generalization error; noise in batch stats can substitute for dropout |
| Weight decay | Mild L2 penalty from the start |

A **large, well-regularized** model often beats a small unregularized one ([Section 11.4](./section-04-selecting-hyperparameters.md)).

---

## Transfer Learning and Copying What Works

If your task resembles a well-studied problem, **copy the best known architecture** — or even **pretrained weights**.

Example: ImageNet-trained CNN features for other vision tasks (Girshick et al., 2015). Fine-tune the head; optionally unfreeze upper layers.

**Unsupervised pretraining:** domain-dependent. Strong in NLP (word embeddings); weaker in vision unless labels are very scarce (semi-supervised). Include in the first baseline only when unsupervised learning is known to help your domain.

---

## NumPy: Three Baselines on Tabular Data

Even for deep learning projects, sklearn baselines on extracted features establish a floor:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(42)
n, d = 500, 20
X = rng.normal(size=(n, d))
# Nonlinear boundary: sum of squares > threshold
y = (X[:, :5] ** 2).sum(axis=1) > 5.0

baselines = {
    "logistic_regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),
    "knn_k5": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),
}

for name, model in baselines.items():
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"{name:22s}  acc={scores.mean():.3f} ± {scores.std():.3f}")
```

For vision, a **simple CNN baseline** might be: 2–3 conv layers (32, 64 filters), ReLU, max-pool, global average pool, linear classifier — before ResNet-scale depth.

---

## NumPy: Minimal CNN-Style Feature + Linear Head

Illustrates the "simple conv then classify" pattern without a framework:

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def conv2d_valid(img, kernel):
    """img: (H, W), kernel: (k, k)"""
    k = kernel.shape[0]
    out = np.zeros((img.shape[0] - k + 1, img.shape[1] - k + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (img[i:i+k, j:j+k] * kernel).sum()
    return out

def extract_features(images, edge_kernel):
    """images: (N, H, W) grayscale"""
    feats = []
    for img in images:
        h = relu(conv2d_valid(img, edge_kernel))
        feats.append([h.mean(), h.std(), h.max()])
    return np.array(feats)

# Toy "digits": random blobs
H, W, N = 16, 16, 200
images = rng.normal(size=(N, H, W))
labels = (images[:, 4:12, 4:12].mean(axis=(1, 2)) > 0).astype(int)

sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
X_feat = extract_features(images, sobel)

lr = LogisticRegression(max_iter=500)
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(X_feat, labels, test_size=0.2, random_state=0)
lr.fit(X_tr, y_tr)
print(f"Simple conv-feature baseline acc: {lr.score(X_te, y_te):.3f}")
```

---

## Worked Example: Street View First Baseline

Goodfellow describes the Street View transcription baseline:

1. **CNN with ReLUs** — standard vision default.
2. **Sequence output via $n$ independent softmaxes** — one per character position; simplest possible sequence head.
3. Each softmax trained like a separate classifier — not yet a joint sequence model.

This deliberately under-modeled the task to get an end-to-end pipeline running. Later iterations replaced ad-hoc confidence (product of softmax outputs) with principled **log-likelihood** and a specialized output layer — only after the baseline exposed coverage limits.

---

## Baseline Checklist

| Step | Action |
|------|--------|
| 1 | Wire data → model → metric in one script |
| 2 | Log train and validation metrics every epoch |
| 3 | Run linear / k-NN baseline on same splits |
| 4 | Match preprocessing across all baselines |
| 5 | Document hardware, seed, and data version |
| 6 | Compare gap to target metric from Section 11.1 |

---

## Common Mistakes

1. **Skipping baselines** — jumping to a 100-layer architecture with no reference point.
2. **Unfair comparisons** — different augmentations, splits, or preprocessing per model.
3. **Over-tuning the baseline** — spending weeks on logistic regression while ignoring the end-to-end pipeline.
4. **No end-to-end test** — perfect component accuracy that fails when composed (detector crop + recognizer).
5. **Ignoring transfer learning** — training ImageNet-scale CNNs from scratch on 5,000 images.

---

## Connections

- **CNN architecture depth:** [Chapter 09](../chapter-09-convolutional-networks/README.md).
- **Regularization defaults:** [Chapter 07 — Regularization](../chapter-07-regularization/README.md).
- **Gathering more data:** [Section 11.3](./section-03-determining-whether-to-gather-more-data.md) — after baseline is running.
- **Ablation of baseline choices:** [Section 11.7](./section-07-ablation-studies.md).

---

## Key Takeaways

1. Establish an end-to-end pipeline with sensible defaults before chasing novelty.
2. Match architecture family to data structure (MLP, CNN, RNN).
3. Use SGD+momentum or Adam, early stopping, and mild regularization from the start.
4. Copy proven models and pretrained weights when tasks are similar.
5. Baselines quantify the value of every later complication.

---

## Reflection Questions

1. When would you deliberately *not* start with a CNN for an image task?
2. Why train independent softmaxes for Street View before a joint sequence model?
3. How do you decide whether transfer learning is worth the integration effort?
4. What metric gap between linear baseline and CNN would convince you depth is necessary?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 11.2. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Girshick, R., et al. (2015). Region-based Convolutional Networks for Accurate Object Detection and Segmentation. [https://arxiv.org/abs/1311.2524](https://arxiv.org/abs/1311.2524)
- Kingma, D. P., et al. (2014). Semi-supervised Learning with Deep Generative Models.

---

**Previous:** [Section 11.1 — Performance Metrics](./section-01-performance-metrics.md)  
**Next:** [Section 11.3 — Determining Whether to Gather More Data](./section-03-determining-whether-to-gather-more-data.md)
