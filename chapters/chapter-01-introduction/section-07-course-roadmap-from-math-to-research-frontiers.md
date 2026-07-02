# Section 1.7: Course Roadmap - From Math to Research Frontiers

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 1 (book roadmap) + Course 3 structure  
> **Prerequisites:** [Sections 1.1-1.6](./section-01-what-is-deep-learning.md); [Course 3 README](../../README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Book's Three-Part Architecture

Goodfellow organizes *Deep Learning* into three parts - a deliberate ramp from prerequisites to practice to research:

```
Part I  - Applied Math & ML Basics     (Ch. 2-5)   → Chapters 02-05
Part II - Modern Deep Network Practice  (Ch. 6-12)  → Chapters 06-12
Part III - Research Frontiers           (Ch. 13-20) → Chapters 13-20
```

Analogy: Part I is learning to read sheet music; Part II is performing standard repertoire; Part III is composing and improvising at the frontier.

This section maps **every chapter** in Course 3, connects it to Goodfellow chapters, and shows how [Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/README.md), [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/README.md), and [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md) fit the journey.


---

## Part I - Mathematical and ML Foundations (Chapters 02-05)

You cannot derive [backpropagation](../../GLOSSARY.md#backpropagation) without comfort manipulating vectors and matrices.

| Chapter | Goodfellow Ch. | Core topics | Why it matters
|--------|----------------|-------------|----------------|
| [02 - Linear Algebra](../chapter-02-linear-algebra/README.md) | 2 | Vectors, matrices, eigendecomposition, SVD | Weights *are* matrices |
| [03 - Probability](../chapter-03-probability-information-theory/README.md) | 3 | Bayes, entropy, KL divergence | Loss functions as probabilities |
| [04 - Numerical Computation](../chapter-04-numerical-computation/README.md) | 4 | Conditioning, [gradient descent](../../GLOSSARY.md#gradient-descent) | Training stability |
| [05 - ML Basics](../chapter-05-machine-learning-basics/README.md) | 5 | Bias-variance, MLE, regularization | When DL generalizes |

> **Readable form:** Part I answers "what language is the book written in?" Skip it only if you already speak fluent linear algebra and probability - most learners should not skip.

Cross-links:

- [Course 2, Appendix A - Mathematical Background](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-a-mathematical-background/README.md)
- [Course 1, Chapter 06 - PCA](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-06-principal-component-analysis/README.md) (SVD preview)

```python
import numpy as np

# Part I shows up everywhere - e.g. gradient of quadratic loss
w = np.array([1.0, -2.0])
X = np.array([[1.0, 0.5], [0.3, -1.0], [2.0, 1.0]])
y = np.array([1.0, 0.0, 1.0])

y_hat = X @ w
loss = np.mean((y_hat - y) ** 2)
grad = (2 / len(y)) * X.T @ (y_hat - y)  # ∂L/∂w

print("Loss:", loss)
print("Gradient:", grad)
```

---

## Part II - Building and Training Deep Networks (Chapters 06-12)

Where theory becomes **architectures you implement**.

| Chapter | Goodfellow Ch. | Core topics | Course 1 bridge
|--------|----------------|-------------|-----------------|
| [06 - Feedforward Networks](../chapter-06-deep-feedforward-networks/README.md) | 6 | XOR, universal approximation, **backprop** | [Chapter 09 - Neural Networks](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-09-neural-networks/README.md) |
| [07 - Regularization](../chapter-07-regularization/README.md) | 7 | Dropout, weight decay, data aug | Overfitting from [Chapter 01 ML](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/section-01-what-is-machine-learning.md) |
| [08 - Optimization](../chapter-08-optimization/README.md) | 8 | SGD, momentum, Adam | Training loops in [Chapter 08 DL](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-08-deep-learning/README.md) |
| [09 - CNNs](../chapter-09-convolutional-networks/README.md) | 9 | Convolution, pooling, ResNet | [Chapter 10 - CNNs](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-10-convolutional-neural-networks/README.md) |
| [10 - Sequence Modeling](../chapter-10-sequence-modeling/README.md) | 10 | RNN, LSTM, seq2seq | [Chapter 13 NLP preview](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-13-natural-language-processing/README.md) |
| [11 - Methodology](../chapter-11-practical-methodology/README.md) | 11 | Debugging, baselines, HP search | [Chapter 07 Ops](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md) |
| [12 - Applications](../chapter-12-applications/README.md) | 12 | Large-scale DL, speech, vision, NLP | Capstone deployment skills |

**Chapter 06** is the **milestone** where [neural networks](../../GLOSSARY.md#neural-network) stop being black boxes - you derive gradients layer by layer. Expect the chain rule to become your close colleague.

Humorous analogy: Part II is driver's ed for [representation learning](../../GLOSSARY.md#representation-learning) - Part I taught traffic laws; now you merge onto the highway.

---

## Part III - Research Topics (Chapters 13-20)

Goodfellow's Part III covers **unsupervised learning**, **generative models**, and **inference** - the mathematical backbone of modern generative AI.

| Chapter | Goodfellow Ch. | Topics | Leads to
|--------|----------------|--------|----------|
| [13 - Linear Factor Models](../chapter-13-linear-factor-models/README.md) | 13 | PCA, ICA, sparse coding | Latent variables |
| [14 - Autoencoders](../chapter-14-autoencoders/README.md) | 14 | Denoising, contractive AE | [Course 4, VAEs](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md) |
| [15 - Representation Learning](../chapter-15-representation-learning/README.md) | 15 | Transfer, distributed reps | Foundation models |
| [16 - Structured Probabilistic Models](../chapter-16-structured-probabilistic-models/README.md) | 16 | Graphical models | [Course 2, Ch. 13-14](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md) |
| [17 - Monte Carlo Methods](../chapter-17-monte-carlo-methods/README.md) | 17 | MCMC, importance sampling | [Course 2, Ch. 12](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-12-quantifying-uncertainty/README.md) |
| [18 - Partition Function](../chapter-18-partition-function/README.md) | 18 | Intractable normalization | Energy-based models |
| [19 - Approximate Inference](../chapter-19-approximate-inference/README.md) | 19 | Variational inference, EM | [Course 4, VAE training](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md) |
| [20 - Deep Generative Models](../chapter-20-deep-generative-models/README.md) | 20 | GANs, DBNs, evaluation | [Course 4 full curriculum](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md) |

> **Readable form:** Part III asks "how do we model and sample the data distribution itself?" - not only classify labels. That's the road to diffusion models and GPT-style generation.

---

## Suggested Study Paths

### Path A - Practitioner (Industry Engineer)

1. Chapters 02-05 (review math as needed)
2. **Deep dive:** 06, 07, 08, 09, 11
3. **Skim:** 10, 12
4. **Reference:** Part III when doing generative work → Course 4

### Path B - Research Student

1. Chapters 02-05 (complete exercises)
2. Chapters 06-12 (implement from scratch at least once)
3. Chapters 13-20 (full) → Course 4 capstone

### Path C - Generative AI Focus (from Course 4 backlink)

1. Do **not** skip 02-08 - VAEs and diffusion need variational inference
2. Priority: 03, 05, 06, 14, 19, 20
3. Parallel: [Course 4 Chapters 01-08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)

```
Week 1-2:   Chapter 01 (here) + Chapter 02
Week 3-4:   Chapters 03-05
Week 5-7:   Chapters 06-08  ← backprop + optimization
Week 8-10:  Chapters 09-10 ← CNNs + sequences
Week 11:    Chapter 11 methodology
Week 12+:   Chapters 12-20 as goals dictate
```

Adjust for your background - Course 1 veterans move faster through Part II's intuition, slower through Part I proofs.

---

## Capstone and Lab Connection

**Chapter 01 Lab:** Deep Learning Landscape Survey (see [README](./README.md)) - compare AlexNet, Transformer, and a generative system across architecture, data, objective, and impact. This lab foreshadows Chapters 09, 10, and 20.

**Course capstone** ([Course 3 README](../../README.md)): implement a research paper from scratch - requires Part II fluency minimum.

---

## How Chapter 01 Fits

You just completed the **orientation**:

| Section | Role in roadmap
|--------|-----------------|
| [1.1 What Is DL?](./section-01-what-is-deep-learning.md) | Defines [deep learning](../../GLOSSARY.md#deep-learning) & [representation learning](../../GLOSSARY.md#representation-learning) |
| [1.2 Who Should Read?](./section-02-who-should-read-this-book.md) | Sets expectations for math depth |
| [1.3 History](./section-03-historical-trends-in-deep-learning.md) | Context for design choices |
| [1.4 Scale](./section-04-increasing-dataset-and-model-scale.md) | Motivation for modern architectures |
| [1.5 Impact](./section-05-increasing-accuracy-and-real-world-impact.md) | Why industry invested |
| [1.6 Ecosystem](./section-06-the-deep-learning-ecosystem.md) | Tools for the journey |
| [1.7 Roadmap](./section-07-course-roadmap-from-math-to-research-frontiers.md) | Navigation (this section) |

**Next concrete step:** [Chapter 02 - Linear Algebra](../chapter-02-linear-algebra/README.md)

---

## Connections Across the Four-Course Ecosystem

```
Course 1 (Applied ML)     → intuition, baselines, first neural nets
        ↓
Course 2 (AIMA)           → agents, search, logic, probability framing
        ↓
Course 3 (Goodfellow)     → math, architectures, training theory  ← YOU ARE HERE
        ↓
Course 4 (Generative DL)  → VAEs, GANs, diffusion, transformers at scale
```

When stuck, ask:

- **Is this a data/baseline issue?** → Course 1, [Chapter 11](../chapter-11-practical-methodology/README.md)
- **Is this a reasoning/planning issue?** → Course 2
- **Is this a training math issue?** → Course 3, Chapters 04-08
- **Is this a sampling/likelihood issue?** → Course 3 Part III + Course 4

---

## Key Takeaways

1. Goodfellow Part I = Chapters 02-05 (math); Part II = 06-12 (practice); Part III = 13-20 (research).
2. **Chapter 06** (backprop) and **Chapter 09** (CNNs) are central **milestones** for most learners.
3. Part III is prerequisite infrastructure for [Course 4 generative modeling](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md).
4. Choose a study path matching practitioner vs research vs generative focus.
5. Chapter 01 complete - begin [Linear Algebra](../chapter-02-linear-algebra/README.md).

---

## Reflection Questions

1. Which Part III chapter aligns with your current job or research interest?
2. What Course 1 project would you redo after Chapter 08 with proper optimization?
3. Where does [Course 2's deep learning chapter](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-21-deep-learning/README.md) overlap vs stay high-level?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 1 - Book organization. [https://www.deeplearningbook.org/contents/intro.html](https://www.deeplearningbook.org/contents/intro.html)
- Course 3 - [Full syllabus](../../README.md)
- Course 4 - [Generative Deep Learning](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/README.md)
- Course 1 - [Applied ML & AI](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/README.md)
- Course 2 - [AI: A Modern Approach](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/README.md)
- Bengio, Y., et al. (2013). Representation Learning: A Review and New Perspectives. [https://arxiv.org/abs/1206.5538](https://arxiv.org/abs/1206.5538)

---

**Previous:** [Section 1.6 - The Deep Learning Ecosystem](./section-06-the-deep-learning-ecosystem.md)  
**Next:** [Chapter 02 - Linear Algebra for Machine Learning](../chapter-02-linear-algebra/README.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
