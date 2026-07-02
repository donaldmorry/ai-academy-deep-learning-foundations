# Section 4.1: Overflow and Underflow

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 4.1  
> **Prerequisites:** [Chapter 03](../chapter-03-probability-information-theory/README.md); [Section 3.3](../chapter-03-probability-information-theory/section-03-common-distributions.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

Digital computers represent real numbers with a **finite number of bits** — typically 32-bit or 64-bit **floating-point** (IEEE 754). Almost every real number incurs **rounding error**. Usually this is harmless, but deep learning chains millions of operations where errors compound. Two failure modes are catastrophic: **underflow** (tiny numbers rounded to zero) and **overflow** (large numbers rounded to infinity).

Goodfellow's Chapter 4.1 warns that algorithms correct in real arithmetic can silently fail in floating-point. The canonical example is [softmax](../../GLOSSARY.md#softmax) — the function at the heart of classification.

---

## Floating-Point Limits

IEEE 754 single precision (float32):

| Quantity | Approximate value |
|----------|-------------------|
| Machine epsilon | $\approx 1.2 \times 10^{-7}$ |
| Smallest positive normal | $\approx 1.2 \times 10^{-38}$ |
| Largest finite | $\approx 3.4 \times 10^{38}$ |

**Underflow:** values smaller than the minimum normal flush to **zero**.  
**Overflow:** values larger than maximum become **$\infty$** (inf).  
**NaN (Not a Number):** results from $\infty - \infty$, $0 \times \infty$, $\log(0)$, etc.

```python
import numpy as np

# Underflow: exp of large negative
x = np.float32(-100)
print(f"exp({x}) = {np.exp(x)}")  # 0.0 in float32

# Overflow: exp of large positive  
x = np.float32(100)
print(f"exp({x}) = {np.exp(x)}")  # inf

# NaN propagation
print(f"inf - inf = {np.inf - np.inf}")  # nan
print(f"log(0) = {np.log(0.0)}")        # -inf → nan in further ops
```

---

## Why Underflow Destroys Algorithms

Many functions behave qualitatively differently at zero vs a small positive number:

- **Division:** $a / 0$ raises errors or produces inf
- **Logarithm:** $\log(0) = -\infty$ → NaN in downstream arithmetic
- **Softmax denominator:** if all $\exp(x_i)$ underflow to 0, $0/0$ is undefined

**Analogy:** Underflow is like a scale that rounds anything lighter than 1 gram to "nothing" — fine for rocks, disastrous for pharmaceuticals.

---

## The Softmax Failure Mode

[Softmax](../../GLOSSARY.md#softmax) converts logits $\mathbf{x}$ to probabilities:

$$
\text{softmax}(x_i) = \frac{\exp(x_i)}{\sum_{j=1}^{n} \exp(x_j)}
$$
> **Readable form:** Each output = exponential of logit / sum of exponentials of all logits.

When all $x_i = c$ with large negative $c$: every $\exp(c) \to 0$, denominator is 0, result undefined.  
When $c$ is large positive: $\exp(c) \to \infty$, overflow before normalization.

```python
import numpy as np

def naive_softmax(x):
    exp_x = np.exp(x)
    return exp_x / exp_x.sum()

x = np.array([1000.0, 1001.0, 999.0])
try:
    result = naive_softmax(x.astype(np.float32))
    print(f"Naive softmax: {result}")  # [nan, nan, nan]
except Exception as e:
    print(e)

# All equal large negative
x_neg = np.array([-1000.0, -1000.0, -1000.0], dtype=np.float32)
print(f"Underflow case: {naive_softmax(x_neg)}")  # [nan, nan, nan]
```

---

## The Stabilization Trick

Subtract $\max_i x_i$ from all logits before exponentiating:

$$
\text{softmax}(\mathbf{x})_i = \frac{\exp(x_i - \max_j x_j)}{\sum_k \exp(x_k - \max_j x_j)}
$$
> **Readable form:** Shift all logits so the largest becomes 0; softmax unchanged (algebraically).

**Why it works:**
- Largest exponent is $\exp(0) = 1$ — no overflow in numerator
- At least one term in denominator is 1 — no division by zero from underflow

Full treatment in [Section 4.5](./section-05-numerically-stable-softmax.md) and [GLOSSARY: Log-Sum-Exp](../../GLOSSARY.md#log-sum-exp).

---

## Catastrophic Cancellation

Subtracting two nearly equal large numbers loses significant digits:

$$
10^8 + 1 - 10^8 = 0 \quad \text{(in float32, not 1)}
$$
> **Readable form:** When operands are huge and close, their difference's precision is destroyed.

Occurs in variance computation $\mathrm{Var}(x) = \mathbb{E}[x^2] - (\mathbb{E}[x])^2$ for large-magnitude $x$. Use the two-pass or Welford's online algorithm instead.

```python
import numpy as np

# Bad: catastrophic cancellation
x = np.float32(1e8) + np.random.randn(1000).astype(np.float32)
var_bad = np.mean(x**2) - np.mean(x)**2

# Good: two-pass
var_good = np.mean((x - np.mean(x))**2)
print(f"Bad variance: {var_bad}, Good: {var_good}")
```

---

## Log-Space Arithmetic

When multiplying many small probabilities, work in log-space and use **log-sum-exp**:

$$
\log \sum_i \exp(z_i) = \max_j z_j + \log \sum_i \exp(z_i - \max_j z_j)
$$
> **Readable form:** Log of sum of exponentials = max plus log of shifted sum.

Never compute `log(softmax(x))` as `np.log(naive_softmax(x))` — implement **log-softmax** directly ([Section 4.5](./section-05-numerically-stable-softmax.md)).

---

## Rounding Error Accumulation in Training

Deep networks apply sequences: affine → activation → affine → ... Each step introduces $\mathcal{O}(\epsilon_{\text{mach}})$ error. Over $L$ layers:

- Errors can **compound** (unstable dynamics)
- Or **average out** (well-conditioned training)

Mixed precision (float16 forward, float32 master weights) increases overflow/underflow risk — loss scaling compensates ([Chapter 08](../chapter-08-optimization/README.md)).

---

## Detecting Silent Failures

```python
import torch

def check_tensor(name, t):
    if torch.isnan(t).any():
        print(f"NaN in {name}")
    if torch.isinf(t).any():
        print(f"Inf in {name}")
    print(f"{name}: min={t.min():.2e}, max={t.max():.2e}")

# Simulate bad training step
logits = torch.tensor([1e4, 1e4 + 1], dtype=torch.float32)
probs = torch.softmax(logits, dim=0)  # PyTorch softmax IS stable
check_tensor("probs", probs)

bad = torch.log(torch.tensor([0.0]))  # log(0)
check_tensor("log(0)", bad)
```

Enable `torch.autograd.set_detect_anomaly(True)` during debugging ([Section 4.7](./section-07-debugging-numerical-issues.md)).

---

## Common Mistakes

1. **Implementing softmax without max subtraction** — fails on real logits from trained networks.
2. **Computing `log(softmax(x))` in two steps** — underflow in softmax propagates to $-\infty$.
3. **Using float16 without loss scaling** — gradient underflow stalls training.
4. **Ignoring NaN until accuracy collapses** — check `loss.isfinite()` every step.
5. **Variance via $\mathbb{E}[x^2] - \mathbb{E}[x]^2$** on large-magnitude data.

---

## Connection to the Course

- [Section 4.5](./section-05-numerically-stable-softmax.md) — production-stable implementations
- [Section 4.7](./section-07-debugging-numerical-issues.md) — NaN hunting
- [Section 6.7](../chapter-06-deep-feedforward-networks/section-07-softmax-and-multinomial-outputs.md) — softmax in classifiers
- PyTorch/TensorFlow handle most cases — but custom losses and research code need manual care

---

## Key Takeaways

1. Finite precision causes rounding; underflow and overflow are the dangerous extremes.
2. Softmax is the textbook example — stabilize by subtracting max logit.
3. Work in log-space for products of probabilities.
4. Catastrophic cancellation destroys precision in naive variance formulas.
5. Monitor for NaN/Inf early — silent corruption wastes GPU hours.

---

## Reflection Questions

1. Why does subtracting a constant from all logits not change softmax output?
2. What happens to `log(softmax(x))` if softmax underflows to zero?
3. When might float16 training fail where float32 succeeds?
4. Why is `log-sum-exp` preferred over `log(sum(exp(x)))`?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4.1. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*.
- [GLOSSARY: Softmax](../../GLOSSARY.md#softmax) | [Log-Sum-Exp](../../GLOSSARY.md#log-sum-exp)

---

**Next:** [Section 4.2 — Ill-Conditioning](./section-02-ill-conditioning.md)
