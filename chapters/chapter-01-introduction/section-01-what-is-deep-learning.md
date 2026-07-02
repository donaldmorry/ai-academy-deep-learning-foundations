# Section 1.1: What Is Deep Learning?

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 1.1  
> **Prerequisites:** [Course 1, Section 1.2](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/section-02-machine-learning-vs-ai-vs-deep-learning.md); [Course 1, Chapter 08](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-08-deep-learning/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Elevator Pitch

Imagine teaching someone to recognize dogs in photos. The classical approach is a checklist: *four legs, fur, tail, barks*. You write hundreds of rules. Then someone shows you a hairless Chinese Crested under a blanket, and your checklist collapses.

[Deep learning](../../GLOSSARY.md#deep-learning) flips the job description. Instead of you writing the checklist, you show the computer millions of labeled photos and say: *figure out what matters*. The network builds its own checklist - first edges, then textures, then ears and snouts, then "dog-ness" - layer by layer.

Goodfellow, Bengio, and Courville define deep learning as a particular kind of [machine learning](../../GLOSSARY.md#machine-learning) that learns **representations** of data through a **composition of many nonlinear transformations**. "Deep" refers to the depth of that composition: many stacked layers, not one clever formula.

---

## Representations: The Hidden Language of Data

Every [machine learning](../../GLOSSARY.md#machine-learning) system consumes some representation of the world:

| Domain | Raw input | One possible representation
|--------|-----------|----------------------------|
| Vision | Pixel grid $x \in \mathbb{R}^{H \times W \times 3}$ | Edges, corners, object parts |
| Speech | Waveform samples | Phonemes, words, sentences |
| NLP | Character or token IDs | Syntax, semantics, topics |
| Tabular | CSV columns | Often used directly |

> **Readable form:** A *representation* is the format the computer uses to think about data. Raw pixels are like a photo printed at 1×1 inch - technically complete, practically useless until reorganized.

Classical pipelines split the work: humans engineer features, algorithms learn a shallow mapping. Deep learning merges both steps into **end-to-end learning** - raw inputs enter one side, task outputs exit the other, and intermediate features are learned jointly with the final task.

This is [representation learning](../../GLOSSARY.md#representation-learning): automatically discovering useful features rather than hand-crafting them. If you've done PCA in [Course 1, Chapter 06](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md), you've seen a *linear* version. Deep networks learn **nonlinear**, **hierarchical** representations.

---

## Depth and Compositionality

A shallow model might compute:

$$
\hat{y} = \sigma(w^\top x + b)
$$
> **Readable form:** Predicted output equals sigmoid of (weight vector dot input plus bias) - a single-layer logistic mapping.

A deep [neural network](../../GLOSSARY.md#neural-network) composes functions:

$$
\hat{y} = f_L\big(f_{L-1}(\cdots f_1(x)\cdots)\big)
$$
> **Readable form:** Predicted output equals composing L layer functions, each transforming the previous layer's representation.

Each layer $f_i$ transforms its input into a new representation $h_i$. Early layers capture simple patterns; later layers combine them into abstractions.

Think of a translation bureau with interns and senior editors:

1. **Layer 1 (intern):** Marks nouns and verbs in a sentence.
2. **Layer 2:** Groups words into phrases.
3. **Layer 3:** Resolves ambiguous pronouns.
4. **Layer 4 (editor):** Produces fluent output.

No single intern knows the full translation - but the **chain** does. Depth buys **compositionality**: complex concepts built from simpler ones, the same way LEGO castles emerge from studs and bricks.

> **Readable form:** Depth means the network learns in stages, like understanding a joke only after you get the setup *and* the punchline - each layer handles one level of "getting it."

Humorous analogy for [backpropagation](../../GLOSSARY.md#backpropagation) (covered fully in [Chapter 06](../chapter-06-deep-feedforward-networks/README.md)): training a deep net is like a game of telephone played **backward**. The final layer says "we wanted 'cat' but got 'toaster'"; the message walks backward through the chain, and each layer adjusts how loudly it speaks. That's how credit (or blame) reaches the earliest pixels.

---

## What Makes It "Deep" vs Just a Neural Network?

Not every [neural network](../../GLOSSARY.md#neural-network) is deep. A single hidden layer can approximate many functions (universal approximation theorem), but **depth** often achieves the same accuracy with far fewer parameters and better generalization on structured data like images and text.

Goodfellow et al. emphasize three defining themes:

1. **Representation learning** - features emerge from data, not from a feature-engineering sprint.
2. **Depth** - many layers of learned transformations.
3. **Scalability** - performance tends to improve with more data, bigger models, and more compute (see [Section 1.4](./section-04-increasing-dataset-and-model-scale.md)).

Deep learning is **not** magic. It is still [supervised learning](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/section-03-supervised-vs-unsupervised-learning.md), [unsupervised learning](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/section-03-supervised-vs-unsupervised-learning.md), or reinforcement learning - just with a particular family of models and training procedures.

---

## A Minimal Deep Network in NumPy

Here is a two-layer network (one hidden layer) for intuition - not production code:

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)

# Toy data: 4 examples, 3 features
X = np.array([[0.0, 0.1, 0.2],
              [0.5, 0.6, 0.7],
              [1.0, 0.0, 1.0],
              [0.2, 0.8, 0.3]])
y = np.array([[0], [1], [1], [0]])  # binary labels

np.random.seed(42)
W1 = np.random.randn(3, 4) * 0.1   # input -> hidden
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1) * 0.1 # hidden -> output
b2 = np.zeros((1, 1))

# Forward pass: representation h = ReLU(X W1 + b1)
h = relu(X @ W1 + b1)
y_hat = sigmoid(h @ W2 + b2)

# Binary cross-entropy loss
eps = 1e-7
loss = -np.mean(y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps))
print(f"Hidden representation shape: {h.shape}")  # (4, 4) - learned features
print(f"Initial loss: {loss:.4f}")
```

The matrix `h` **is** the learned representation: four new features per example, nonlinear combinations of the original three. Add more layers and `h` becomes hierarchically richer. Training adjusts `W1`, `b1`, `W2`, `b2` via [gradient descent](../../GLOSSARY.md#gradient-descent) - the engine we'll formalize in [Chapter 04](../chapter-04-numerical-computation/README.md) and [Chapter 08](../chapter-08-optimization/README.md).

---

## Deep Learning in the AI Landscape

From [Course 2's rational-agent view](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-02-intelligent-agents/README.md), deep learning is one tool in the agent's toolbox - excellent for perception and pattern recognition, often paired with search, logic, or planning.

| Approach | Strength | Example
|----------|----------|---------|
| Classical ML | Tabular data, interpretability | [Random forests](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-02-regression-models/section-04-ensemble-methods-random-forests-and-gradient-boosting.md) |
| Deep learning | Images, speech, text, scale | ResNet, Whisper, GPT |
| Symbolic AI | Exact reasoning, constraints | [Course 2, Ch. 7-9](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-07-logical-agents/README.md) |

**When to reach for deep learning:**

- Large datasets (typically thousands to millions of examples).
- High-dimensional unstructured inputs.
- You lack domain features but have labels (or self-supervision signals).

**When to pause:**

- Small tabular sets with strong baselines - start with [Course 1, Chapters 02-05](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-02-regression-models/README.md).
- Hard interpretability requirements without approximation tools.
- Strict latency or memory budgets on edge devices.

---

## The Book's Central Claim

Goodfellow et al. argue that deep learning succeeded where earlier [neural network](../../GLOSSARY.md#neural-network) research stalled because three trends aligned: ** bigger datasets**, ** bigger models**, and ** better hardware/software** - not because the 1980s researchers were wrong about the core idea. [Section 1.3](./section-03-historical-trends-in-deep-learning.md) tells that story; [Section 1.4](./section-04-increasing-dataset-and-model-scale.md) quantifies the scale.

---

## Key Takeaways

1. Deep learning = [representation learning](../../GLOSSARY.md#representation-learning) with **deep** (multi-layer) composition.
2. End-to-end learning replaces hand-crafted feature pipelines for many perceptual tasks.
3. Depth enables hierarchical abstractions - edges → parts → objects → decisions.
4. It is a subset of ML, not a replacement for all of [AI](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-01-introduction/README.md).
5. Practical success depends on data, model size, compute, and sound methodology ([Chapter 11](../chapter-11-practical-methodology/README.md)).

---

## Reflection Questions

1. For your favorite application (maps, music, medicine), what would layer 1 vs layer 4 representations look like?
2. Why might a deep model fail on a 200-row spreadsheet that a gradient boosted tree handles well?
3. How does representation learning differ from the PCA you saw in Course 1?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 1. MIT Press. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bengio, Y., Courville, A., & Vincent, P. (2013). Representation Learning: A Review and New Perspectives. [https://arxiv.org/abs/1206.5538](https://arxiv.org/abs/1206.5538)
- LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, 521(7553), 436-444. [https://www.nature.com/articles/nature14539](https://www.nature.com/articles/nature14539)
- Course 1 - [ML vs AI vs Deep Learning](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/section-02-machine-learning-vs-ai-vs-deep-learning.md)

---

**Next:** [Section 1.2 - Who Should Read This Book?](./section-02-who-should-read-this-book.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
