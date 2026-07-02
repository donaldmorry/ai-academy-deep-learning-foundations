# Section 12.3: Speech Recognition

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 12.3  
> **Prerequisites:** [Section 12.2](./section-02-computer-vision-applications.md); [Chapter 10 - Sequence Modeling](../chapter-10-sequence-modeling/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)    
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The ASR Problem

Goodfellow defines automatic speech recognition (ASR) as mapping an acoustic signal to the word sequence the speaker intended. Let $X = (x^{(1)}, \ldots, x^{(T)})$ be acoustic frames (typically 20ms windows) and $\mathbf{y} = (y_1, \ldots, y_N)$ the word sequence.

$$
f^*_{\text{ASR}}(X) = \arg\max_{\mathbf{y}} P^*(\mathbf{y} \mid X)
$$
> **Readable form:** Pick the most probable word sequence given the audio frames.

Analogy: ASR is like a stenographer who hears a blurry recording and must type the exact transcript - every phoneme boundary and homophone matters.
---

## From GMM-HMM to Deep Acoustic Models

For decades, **GMM-HMM** systems dominated: HMMs modeled phoneme sequences; GMMs mapped states to spectral features. Deep nets first augmented GMMs with learned features, then replaced GMMs entirely. Breakthroughs around 2009-2012 used **unsupervised pretraining** (RBMs) before supervised fine-tuning on TIMIT and large-vocabulary tasks.

Goodfellow reports ~30% word-error-rate improvements when deep acoustic models replaced GMMs - unprecedented after a decade of plateau.
---

## Convolutional and Recurrent Acoustic Models

**Time-delay neural networks** share weights across time; **2-D convnets** treat spectrograms as images (time × frequency). Deep **LSTMs** with MAP alignment and **CTC** (Connectionist Temporal Classification) enabled end-to-end training without forced frame-level alignment.

CTC defines a distribution over alignments between $T$ frames and $N$ labels, marginalizing over all valid paths with blank tokens.

$$
\mathcal{L}_{\text{CTC}} = -\log \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p(\pi_t \mid x^{(t)})
$$
> **Readable form:** Sum probabilities of all frame-to-label paths that collapse to the target word sequence.
---

## End-to-End ASR Pipeline

| Component | Role |
|-----------|------|
| Feature extraction | Mel filterbanks, MFCCs, or raw waveform |
| Acoustic model | CNN/LSTM/Transformer → phoneme or char logits |
| Language model | n-gram or neural LM rescoring |
| Decoder | Beam search over word/char hypotheses |

Modern systems increasingly use **attention-based seq2seq** and **transducers** that fold LM into the neural model. Mobile deployment demands model compression ([Section 12.1](./section-01-large-scale-deep-learning.md)).
---

## Challenges in Production ASR

- **Speaker variability** - accent, pitch, microphone quality
- **Noise and reverberation** - data augmentation and robust features
- **Latency** - streaming vs batch; look-ahead constraints
- **Vocabulary** - open-vocabulary with subword units (BPE, wordpieces)

Goodfellow notes speech as an early deep learning success after vision, with similar themes: scale, end-to-end learning, and hardware (GPUs).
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
import torch
import torch.nn as nn

class SimpleCTCHead(nn.Chapter):
    """Frame-wise logits for CTC over characters."""
    def __init__(self, input_dim, num_chars):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 256, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, num_chars + 1)  # +1 for CTC blank
    def forward(self, x):
        h, _ = self.lstm(x)
        return self.fc(h)

# Training uses torch.nn.CTCLoss after log_softmax on lengths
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

1. Ignoring train/serve sample rate mismatch.
2. CTC without blank token handling.
3. Evaluating on clean studio audio only.
4. Skipping language model rescoring at scale.

---

## Tradeoff Summary

| Goal | Favor | Avoid |
|------|-------|-------|
| Low latency streaming | Small RNN + greedy decode | Huge transformer beam search |
| Noisy environments | Augmentation + robust features | Clean-speech-only training |

---

## Connections to Other Courses

| Topic | Where it deepens |
|-------|------------------|
| Sequence models | [Chapter 10](../chapter-10-sequence-modeling/README.md) |
| HMM / probabilistic models | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-13-probabilistic-reasoning/README.md) |
| Speech in applications | [Course 2](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-23-natural-language-processing/README.md) |

---

## Key Takeaways

1. ASR maps acoustic frames to word sequences via $P(\mathbf{y} \mid X)$.
2. GMM-HMM gave way to deep acoustic models with large WER gains.
3. CTC enables end-to-end alignment without frame labels.
4. Conv and RNN architectures exploit spectrogram structure.
5. Production ASR needs LM, decoding, and compression.

---

## Reflection Questions

1. What role does the CTC blank symbol play?
2. Why did 2-D convnets help speech?
3. When is a separate language model still needed?
4. How does speaker variability affect features?
5. What limits of supervised ASR motivate generative models?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch.12.3. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Graves, A., et al. (2006). Connectionist Temporal Classification.
- [Chapter 10 - Sequence Modeling](../chapter-10-sequence-modeling/README.md)

---

**Next:** [Section 12.4 - Natural Language Processing](./section-04-natural-language-processing.md)

---

## Assessment Practice

Use the shared [Assessment Appendix](../../ASSESSMENT_APPENDIX.md) for concept audits, worked examples, implementation checks, experiment logs, oral-exam prompts, and deliverable checklists.
