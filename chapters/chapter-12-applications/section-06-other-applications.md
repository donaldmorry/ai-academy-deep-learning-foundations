# Section 12.6: Other Applications

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 12.6  
> **Prerequisites:** [Section 12.5](./section-05-recommendation-systems.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## Beyond Vision, Speech, and Language

Goodfellow surveys additional domains where [deep learning](../../GLOSSARY.md#deep-learning) replaced hand-crafted pipelines: **drug discovery**, **games**, **robotics**, and **time series**. Each domain imposes different input structure, label scarcity, and safety constraints.
---

## Drug Discovery and Chemoinformatics

Molecular activity prediction maps molecular graphs or fingerprints to properties (toxicity, binding affinity). Convolutions on graphs and feedforward nets on fingerprints predict bioactivity from structure.

$$
\hat{y} = f(\text{graph}(\text{molecule}))
$$
> **Readable form:** Predict property y from a neural network on the molecular graph representation.

Limited labeled assays make **transfer learning** and **semi-supervised** methods critical - Part III generative models help explore chemical space.
---

## Games and Reinforcement Learning

Game-playing systems (Atari DQN, AlphaGo era) combine deep nets with **reinforcement learning**: policy and value networks map states to actions. Goodfellow connects this to [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-22-reinforcement-learning/README.md) rational agents maximizing cumulative reward.

$$
\pi(a \mid s) = \text{{softmax}}(f_\theta(s))
$$
> **Readable form:** Policy outputs action probabilities given game state s.
---

## Robotics and Time Series

Robotics stacks perception (vision), planning, and control - deep nets handle perception and learned dynamics. **Time series** forecasting (finance, sensors) uses RNNs and convolutions over temporal windows; irregular sampling and missing data complicate deployment.

| Domain | Input | Typical architecture |
|--------|-------|---------------------|
| Robotics | Images, proprioception | CNN + policy net |
| Finance | Price sequences | LSTM, Temporal CNN |
| Healthcare | EHR time series | RNN + attention |
---

## Common Themes Across Domains

1. End-to-end learning when labels exist at scale
2. [Representation learning](../../GLOSSARY.md#representation-learning) when labels are scarce
3. Simulation and synthetic data for safety-critical training
4. Interpretability and uncertainty for regulated domains

These themes bridge Part II practice to Part III research ([Section 12.7](./section-07-from-applications-to-research.md)).
---

## Worked Intuition Checklist

Before deploying any model from this section, walk through a minimal example by hand:

1. Write the key equation in your own symbols and verify dimensions.
2. Trace one forward pass on a toy input (scalar, 2×2, or short sequence).
3. Identify the preprocessing step most likely to differ between train and serve.
4. Name one failure mode Goodfellow warns about for this application domain.
5. State which Part III technique could address a limitation of pure supervised learning here.

| Debugging signal | Likely cause |
|------------------|--------------|
| Train great, deploy poor | Preprocessing or resolution skew |
| Metric flat despite capacity | Wrong loss or class imbalance |
| OOM at modest batch | Model parallel or checkpointing needed |
| Reconstruction perfect, useless h | Identity mapping or no bottleneck |

### Mini exercise

Pick one equation from this section and specialize it to batch size $B=2$ and feature dimension $d=3$. Write the shapes of every tensor in the forward pass.
---

## Historical Note (Goodfellow et al.)

The textbook documents the transition from hand-crafted pipelines to end-to-end [deep learning](../../GLOSSARY.md#deep-learning). Principles that remain valid:

1. Match model capacity to data and task complexity.
2. Exploit domain structure (convolution for images, recurrence for sequences).
3. Scale compute and data when algorithms plateau.
4. Recognize when [generative models](../../GLOSSARY.md#generative-model) or [unsupervised learning](../../GLOSSARY.md#unsupervised-learning) are needed.

Modern transformers and diffusion models extend these foundations rather than replacing them.
---

## Notation and Conventions

Follow [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md) and [GLOSSARY.md](../../GLOSSARY.md) throughout Course 3. Consistent notation lets you move between Chapters 12-14 and [Course 4](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-01-generative-modeling/README.md) without relearning symbols.
---

## Self-Check Before Moving On

Without looking at the code example: state the main objective in words, list two tunable hyperparameters, explain one tradeoff row, and describe the link to the next section.

---

## Code Example

```python
import torch, torch.nn as nn

class TimeSeriesCNN(nn.Chapter):
    def __init__(self, in_ch, hidden):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, hidden, kernel_size=3, padding=1)
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=-1))
```

---

## Implementation Notes for Practitioners

When translating Goodfellow's notation into PyTorch or JAX:

- Distinguish **batch** and **feature** dimensions in matmul.
- Use log-space for products of probabilities.
- Seed RNGs for reproducibility ([Chapter 11](../chapter-11-practical-methodology/README.md)).
- Serialize `preprocess_config` alongside `state_dict` for serving.

### Validation protocol

| Step | Action |
|------|--------|
| 1 | Hold out stratified validation set |
| 2 | Tune hyperparameters on val only |
| 3 | Report test metrics once at end |
| 4 | Document data version and model hash |

---

## Common Pitfalls

1. Applying vision pipelines to non-image data blindly.
2. Ignoring safety constraints in robotics.
3. Overfitting financial noise.
4. Small-molecule data leakage across assays.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Sample efficiency | Simulation + pretrain | Pure online RL |
| Interpretability | Sparse linear on fingerprints | Deep black box only |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Reinforcement learning | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-22-reinforcement-learning/README.md) |
| Time series ML | [Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-01-machine-learning/README.md) |

---

## Key Takeaways

1. Deep learning generalizes beyond vision/speech/NLP with domain-specific structure.
2. Molecular ML uses graphs and fingerprints.
3. Games connect deep nets to reinforcement learning.
4. Robotics and time series need temporal models.
5. Label scarcity motivates Part III methods.

---

## Reflection Questions

1. How do graph convolutions represent molecules?
2. Why simulation helps robotics?
3. What makes finance time series hard?
4. When is RL preferable to supervised?
5. Which domains need generative models most?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.12.6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Mnih, V., et al. (2015). Human-level control through deep RL.

---

**Next:** [Section 12.7 - From Applications to Research](./section-07-from-applications-to-research.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
