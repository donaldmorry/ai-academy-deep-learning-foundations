# Chapter 11: Practical Methodology

> **Source:** *Deep Learning — Goodfellow, Bengio & Courville*, Chapter 11
> **Part:** Part II: Deep Networks — Modern Practice
> **Estimated time:** 10–12 hours
> **Prerequisites:** [Chapter 10 — Sequence Modeling](../chapter-10-sequence-modeling/README.md); [Course 1 — Chapter 07: Operationalizing Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)

---

## Chapter Overview

Theory without methodology produces unreproducible results. This chapter teaches the disciplined workflow of deep learning research and engineering: metric selection, baseline establishment, error analysis, ablation studies, hyperparameter search, debugging training failures, and deciding when to collect more data versus improve the model.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Select appropriate evaluation metrics for classification, regression, and generation
2. Establish strong baselines before pursuing complex architectures
3. Perform systematic error analysis on failure cases
4. Design ablation studies to isolate component contributions
5. Apply hyperparameter search strategies efficiently
6. Debug common training pathologies: NaN loss, mode collapse preview, stagnant metrics
7. Decide between more data, better features, and model changes
8. Document experiments for reproducibility

---

## Sections

| # | Section | Topics |
|---|--------|--------|
| 11.1 | [Performance Metrics](./section-01-performance-metrics.md) | Accuracy, F1, AUC, perplexity, BLEU, FID preview |
| 11.2 | [Default Baselines](./section-02-default-baselines.md) | Linear models, nearest neighbors, simple CNNs |
| 11.3 | [Determining Whether to Gather More Data](./section-03-determining-whether-to-gather-more-data.md) | Learning curves; data vs model bottlenecks |
| 11.4 | [Selecting Hyperparameters](./section-04-selecting-hyperparameters.md) | Manual tuning; random search; population-based training preview |
| 11.5 | [Debugging Strategies](./section-05-debugging-strategies.md) | Overfit small batch; gradient checks; activation histograms |
| 11.6 | [Error Analysis](./section-06-error-analysis.md) | Confusion matrices; saliency; failure clustering |
| 11.7 | [Ablation Studies](./section-07-ablation-studies.md) | Component removal; controlled comparisons |
| 11.8 | [Reproducibility](./section-08-reproducibility.md) | Seeds, versioning, logging, experiment tracking |

---

## Lab / Project

See also: [Lab 11](./section-lab-11-practical-methodology.md)

**Lab 11: End-to-End ML Experiment**

Define a classification problem, establish three baselines, train a deep model, run hyperparameter search (≥20 trials), perform error analysis on the worst 20% of predictions, and write a reproducible experiment report with ablation of one architectural choice.

---

## Connections to Other Courses

| Topic in this chapter | Where it deepens |
|---------------------|------------------|
| Model deployment | Course 1, Chapter 07 — operationalizing ML in production |
| Experimental AI methodology | Course 2, Chapter 01 — scientific approach to AI |
| GAN evaluation and tuning | Course 4, Chapter 04 — generative training methodology |

---

## Prerequisites

- [Chapter 10 — Sequence Modeling](../chapter-10-sequence-modeling/README.md)
- [Course 1 — Chapter 07: Operationalizing Models](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-07-operationalizing-models/README.md)

---

## Self-Assessment

1. Why establish a simple baseline before building a deep model?
2. What does a learning curve tell you about data vs model limits?
3. How do you debug a model that achieves 50% training accuracy on MNIST?
4. What is an ablation study and when is it necessary?
5. Which metric would you use for imbalanced fraud detection?
6. What information should every experiment log contain?
7. When is gathering more data the wrong response to poor performance?

---

**Previous:** [Chapter 10 — Sequence Modeling: Recurrent and Recursive Nets](../chapter-10-sequence-modeling/README.md)
**Next:** [Chapter 12 — Applications](../chapter-12-applications/README.md)
