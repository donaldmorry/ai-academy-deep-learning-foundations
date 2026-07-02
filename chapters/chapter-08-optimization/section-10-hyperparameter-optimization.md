# Section 8.10: Hyperparameter Optimization

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 8.7  
> **Prerequisites:** [Section 8.9](./section-08-optimization-strategies.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Search Space Problem

Neural networks have **hyperparameters** - learning rate, batch size, weight decay, architecture depth - that are not updated by backpropagation. Goodfellow emphasizes that systematic search beats manual guessing, especially when dozens of knobs interact nonlinearly.

Poor hyperparameters can make a great architecture look hopeless; good ones can rescue a mediocre one. [Chapter 11](../chapter-11-practical-methodology/section-04-selecting-hyperparameters.md) integrates this into full experimental methodology.

---

## Grid Search and Its Limits

**Grid search** evaluates every combination on a Cartesian grid:

| lr | weight decay | trials |
|----|--------------|--------|
| 0.001 | 0 | 1 |
| 0.001 | 0.01 | 2 |
| 0.01 | 0 | 3 |
| 0.01 | 0.01 | 4 |

> **Readable form:** Exhaustive grid - 4 trials for 2 values each of 2 hyperparameters.

**Problem:** In $d$ dimensions with $k$ values each, cost is $k^d$. Ten hyperparameters with 5 values each = $5^{10} \approx 10^7$ trainings - impossible.

Worse: if only **two** hyperparameters matter, grid search wastes trials on irrelevant dimensions.

---

## Random Search

**Random search** samples each hyperparameter independently from a chosen distribution (log-uniform for LR, uniform for dropout):

$$
\lambda_i \sim p_i(\lambda)
$$
> **Readable form:** Draw each hyperparameter from its own distribution - not a grid product.

Bergstra & Bengio (2012) showed random search finds good configs faster in high dimensions because it **explores more distinct values** of each important parameter.

```python
import random
import json

def sample_config():
    return {
        "lr": 10 ** random.uniform(-5, -2),  # log-uniform
        "weight_decay": 10 ** random.uniform(-6, -2),
        "dropout": random.uniform(0.1, 0.5),
        "batch_size": random.choice([32, 64, 128, 256]),
    }

trials = [sample_config() for _ in range(50)]
with open("search_space.json", "w") as f:
    json.dump(trials, f, indent=2)
```

**Rule of thumb:** Allocate budget proportional to expected impact - spend 50% of trials on learning rate and batch size before tuning exotic augmentation knobs.

---

## Bayesian Optimization

After each trial, fit a **surrogate model** (Gaussian process) mapping config $\rightarrow$ validation loss. An **acquisition function** picks the next config to maximize expected improvement.

| Component | Role |
|-----------|------|
| Surrogate | Cheap approximation of expensive training |
| Acquisition (EI, UCB) | Balance explore vs exploit |
| Observation | Validation loss from completed trial |

Libraries: Optuna, Ray Tune, Hyperopt. Cost: overhead grows with trial count; best when **each training run takes hours**.

---

## Population-Based Training (PBT)

Workers train in parallel; periodically **underperformers copy weights** from leaders and **mutate** hyperparameters (e.g., multiply LR by 0.8 or 1.2). Adapts hyperparameters **during** training rather than restarting from scratch.

Useful in reinforcement learning and large-scale vision when wall-clock matters more than theoretical purity.

---

## What to Tune First

| Priority | Hyperparameters | Why |
|----------|-----------------|-----|
| 1 | Learning rate, batch size | Dominant effect on convergence |
| 2 | Weight decay, dropout | Generalization |
| 3 | Architecture (depth, width) | Capacity |
| 4 | Augmentation strength | Data regularization |
| 5 | Optimizer betas (Adam) | Usually defaults work |

Always tune on **validation** loss - never the test set ([Chapter 05](../chapter-05-machine-learning-basics/section-05-hyperparameters-and-validation.md)).

---

## Logging and Reproducibility

Every trial should record:

```
trial_id, seed, git_commit, config_json, val_loss_curve, best_epoch, hardware
```

Without logs, you cannot reproduce the best run or explain why trial 37 beat trial 12. [Section 11.8](../chapter-11-practical-methodology/section-08-reproducibility.md) expands this discipline.

---

## Automated vs Human-in-the-Loop

| Approach | When |
|----------|------|
| Manual sweep (3-5 LRs) | Early prototyping, small models |
| Random search (20-100 trials) | Standard research projects |
| Bayesian / PBT | Expensive training, tight deadlines |
| Neural architecture search | Architecture itself is the hyperparameter |

Goodfellow warns against **premature** massive search before debugging - fix data pipeline bugs first ([Chapter 11](../chapter-11-practical-methodology/section-05-debugging-strategies.md)).

---

## Coordinate Descent and Line Search (Related Ideas)

**Coordinate descent** optimizes one hyperparameter at a time while holding others fixed - related to grid search but adaptive. **Line search** along gradient direction finds optimal step size $\eta$ per iteration; L-BFGS often includes Wolfe line search conditions.

These appear in classical optimization libraries bundled with scipy and in some AutoML tools that wrap training scripts.

---

## Multi-Fidelity Search

When full training is expensive, **successive halving** trains many configs on small budgets (few epochs, subset of data) and promotes only top performers to longer runs. Combines with random/Bayesian search in libraries like Ray Tune - practical engineering beyond textbook grid search.

```python
# Conceptual successive halving
configs = sample_configs(64)
for budget in [1, 3, 9, 27]:  # epochs
    results = [train_short(c, epochs=budget) for c in configs]
    configs = top_k(configs, results, k=len(configs)//3)
best = train_full(configs[0])
```

---

## Common Pitfalls

| Pitfall | Consequence |
|---------|-------------|
| Tuning on test set | Overly optimistic reported performance |
| Too few trials | Miss good regions of search space |
| Changing multiple knobs per ablation | Cannot attribute improvements |
| Ignoring seed variance | Lucky trial looks like best algorithm |

---

## Experiment Tracker Integration

Log hyperparameter sweeps to Weights & Biases, MLflow, or TensorBoard HParams:

```python
# Example: log one trial
trial = {"lr": 3e-4, "wd": 0.01, "dropout": 0.3}
# tracker.log_params(trial)
# tracker.log_metric("val_acc", 0.91, step=epoch)
```

Parallel coordinates plots across trials reveal which knobs correlate with validation performance - faster than reading 50 separate log files.

---

## Population-Based Training (Preview)

**PBT** trains a population of models in parallel; underperformers copy weights from winners and **mutate** hyperparameters (learning rate, weight decay) mid-training. Goodfellow's methodology chapter and modern large-scale labs use variants when manual sweeps are too slow.

```
Worker A: val loss ↓  →  keep LR=1e-3
Worker B: val loss ↑  →  copy A's weights, try LR=3e-4
```

> **Readable form:** Evolutionary search over hyperparameters while training - not just after training.

Useful when optimal LR shifts during training (warmup then decay) and you want automation without hundreds of independent restarts.

---

## Sweeps vs Manual Tuning Budget

| Budget | Strategy |
|--------|----------|
| 5 trials | Manual: LR, batch size, one regularizer |
| 20 trials | Random search over 4-5 dims |
| 100+ trials | Bayesian optimization or ASHA/Hyperband |
| Cluster-scale | PBT or population search |

Always **fix the data pipeline and seed protocol** before sweeping - otherwise you optimize noise from preprocessing bugs ([Chapter 11](../chapter-11-practical-methodology/section-05-debugging-strategies.md)).

---

## Key Takeaways

1. Grid search explodes combinatorially - random search is often better in high dimensions.
2. Bayesian optimization is sample-efficient when each trial is costly.
3. Prioritize learning rate and batch size in search budgets.
4. Validation metric selects hyperparameters; test set stays sealed.
5. Log every trial configuration for reproducibility.

---

## Reflection Questions

1. Why does random search explore important dimensions more efficiently than grid search?
2. What is the acquisition function's role in Bayesian optimization?
3. Which hyperparameter would you sweep first on a new dataset?
4. What is wrong with selecting hyperparameters based on test accuracy?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, §8.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. [https://arxiv.org/abs/1206.2944](https://arxiv.org/abs/1206.2944)
- Course 3 - [Chapter 11: Practical Methodology](../chapter-11-practical-methodology/README.md)

---

**Next:** [Chapter 09 - Convolutional Networks](../chapter-09-convolutional-networks/README.md)



