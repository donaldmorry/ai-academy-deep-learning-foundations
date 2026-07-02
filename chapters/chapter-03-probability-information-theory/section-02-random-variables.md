# Section 3.2: Random Variables

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 3.2–3.5  
> **Prerequisites:** [Section 3.1](./section-01-why-probability.md); [Chapter 02 — Linear Algebra](../chapter-02-linear-algebra/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

A **random variable** is a formal name for a quantity that can take different values according to chance. Think of it as a labeled urn: the variable $X$ tells you *what* you are measuring (e.g., "tomorrow's temperature"), while the **probability distribution** tells you *how likely* each outcome is.

Goodfellow uses lowercase plain letters for the variable ($x$) and lowercase script for particular values it might take ($\mathbf{x}$). Vector-valued quantities use bold: random vector $\mathbf{x}$, realization $\mathbf{x}$. On its own, a random variable is just a list of possible states — it must be paired with a distribution to make probabilistic statements.

---

## Discrete vs Continuous Random Variables

A **discrete random variable** has a finite or countably infinite set of states. Coin flip $\{H, T\}$, die roll $\{1,\ldots,6\}$, word token from a vocabulary — all discrete. States need not be integers; they can be named categories with no numeric meaning.

A **continuous random variable** takes real values: height, pixel intensity, model weight after training. We cannot assign probability to an exact point $x = 1.734829\ldots$; instead we discuss intervals and densities.

| Type | Distribution object | Probability of state $x$ | Normalization |
|------|---------------------|--------------------------|---------------|
| Discrete | [PMF](../../GLOSSARY.md#pmf) $P(x)$ | Direct: $P(X=x)$ | $\sum_x P(x) = 1$ |
| Continuous | [PDF](../../GLOSSARY.md#pdf) $p(x)$ | Via integral: $P(x \in [a,b]) = \int_a^b p(x)\,dx$ | $\int p(x)\,dx = 1$ |

> **Analogy:** A PMF is like a histogram with bars that sum to 100%. A PDF is like a smooth hill — the *area* under a slice gives probability, not the height at a single point.

---

## Probability Mass Functions (PMF)

For discrete $X$, the **probability mass function** $P(x) = P(X=x)$ maps each state to a probability in $[0,1]$. Requirements:

1. $P(x) \geq 0$ for all $x$
2. $\sum_{x \in \mathcal{X}} P(x) = 1$ (**normalization**)

**Uniform distribution** on $k$ equally likely states:

$$
P(x = x_i) = \frac{1}{k}
$$
> **Readable form:** Each of $k$ outcomes gets equal probability $1/k$.

```python
import numpy as np

# Fair six-sided die: discrete uniform on {1,...,6}
k = 6
pmf = np.ones(k) / k
assert np.isclose(pmf.sum(), 1.0)

# Probability of rolling even number
even_outcomes = [1, 3, 5]  # indices 0,2,4 → values 2,4,6
p_even = pmf[[1, 3, 5]].sum()
print(f"P(even) = {p_even:.3f}")  # 0.5
```

---

## Probability Density Functions (PDF)

For continuous $X$, the **probability density function** $p(x)$ satisfies:

1. $p(x) \geq 0$ everywhere (density can exceed 1 on narrow intervals!)
2. $\int_{-\infty}^{\infty} p(x)\,dx = 1$

The probability of landing in an infinitesimal interval $\delta x$ is approximately $p(x)\,\delta x$. For set $S$:

$$
P(x \in S) = \int_S p(x)\,dx
$$
> **Readable form:** Probability of $x$ in region $S$ = area under the density curve over $S$.

**Uniform on $[a,b]$:**

$$
u(x; a, b) = \begin{cases} \frac{1}{b-a} & \text{if } x \in [a,b] \\ 0 & \text{otherwise} \end{cases}
$$
> **Readable form:** Constant height $1/(b-a)$ inside the interval; zero outside; total area = 1.

```python
from scipy import stats

# Uniform on [2, 5]: height = 1/3
a, b = 2.0, 5.0
dist = stats.uniform(loc=a, scale=b - a)

print(f"P(3 ≤ X ≤ 4) = {dist.cdf(4) - dist.cdf(3):.4f}")  # ≈ 0.333
print(f"PDF at x=3: {dist.pdf(3):.4f}")  # ≈ 0.333 (not a probability!)
```

---

## Cumulative Distribution Functions (CDF)

The **cumulative distribution function** $F(x) = P(X \leq x)$ unifies discrete and continuous cases:

$$
F(x) = \sum_{x_i \leq x} P(x_i) \quad \text{(discrete)} \qquad F(x) = \int_{-\infty}^{x} p(t)\,dt \quad \text{(continuous)}
$$
> **Readable form:** CDF at $x$ = total probability mass up to and including $x$.

Properties: non-decreasing, $F(-\infty)=0$, $F(\infty)=1$. For continuous variables, $p(x) = \frac{dF}{dx}$.

See [GLOSSARY: CDF](../../GLOSSARY.md#cdf).

---

## Joint, Marginal, and Conditional Distributions

When multiple random variables interact, we need **joint distributions**. For discrete $X, Y$:

$$
P(x, y) = P(X=x, Y=y)
$$
> **Readable form:** Joint probability = probability that $X$ takes $x$ AND $Y$ takes $y$ simultaneously.

**Marginal distribution** — distribution over a subset, summing (or integrating) out the rest:

$$
P(x) = \sum_y P(x, y)
$$
> **Readable form:** Marginal of $X$ = sum of joint probabilities over all $Y$ values.

The name comes from computing margins of a joint probability table.

**Conditional distribution** — distribution of one variable given another:

$$
P(y \mid x) = \frac{P(x, y)}{P(x)}
$$
> **Readable form:** Conditional = joint divided by marginal of the given variable.

```python
import numpy as np

# Joint PMF: weather (S=sunny, R=rain) × umbrella (U=yes, N=no)
#               U       N
joint = np.array([[0.15, 0.35],   # S
                  [0.30, 0.20]])  # R

assert np.isclose(joint.sum(), 1.0)

# Marginal P(weather)
p_weather = joint.sum(axis=1)
print(f"P(sunny)={p_weather[0]:.2f}, P(rain)={p_weather[1]:.2f}")

# Conditional P(umbrella | rain) = P(rain, umbrella) / P(rain)
p_rain = p_weather[1]
p_umbrella_given_rain = joint[1, 0] / p_rain
print(f"P(umbrella | rain) = {p_umbrella_given_rain:.2f}")  # 0.60
```

---

## The Chain Rule of Conditional Probabilities

Any joint distribution factorizes via repeated conditioning:

$$
P(x^{(1)}, \ldots, x^{(n)}) = P(x^{(1)}) \prod_{i=2}^{n} P(x^{(i)} \mid x^{(1)}, \ldots, x^{(i-1)})
$$
> **Readable form:** Joint = first variable alone × each next variable given all previous.

This identity underlies **autoregressive** language models, Bayesian networks, and the factorization assumptions in [Section 3.8](./section-08-structured-probabilistic-models.md).

---

## Independence and Conditional Independence

Variables $X$ and $Y$ are **independent** if knowing one tells you nothing about the other:

$$
P(y \mid x) = P(y) \quad \Leftrightarrow \quad P(x, y) = P(x)\, P(y)
$$
> **Readable form:** Independent = joint factors into separate marginals.

**Conditional independence** $X \perp Y \mid Z$ means: given $Z$, $X$ and $Y$ are independent. Naive Bayes classifiers ([Course 1](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-04-text-classification/section-04-naive-bayes-for-text.md)) assume features are conditionally independent given the class label — a simplifying assumption that often works surprisingly well for text.

---

## Random Vectors in Deep Learning

A minibatch of $m$ examples $\mathbf{X} \in \mathbb{R}^{m \times d}$ treats each row as a realization of a $d$-dimensional random vector. Pixel images, word embeddings, and weight vectors are all continuous random vectors during training (weights are random if we adopt a Bayesian view).

The **multivariate Gaussian** (developed in [Section 3.3](./section-03-common-distributions.md)) is the workhorse for modeling continuous vectors and connects directly to MSE loss.

---

## Common Mistakes

1. **Treating PDF values as probabilities.** $p(3.0) = 2.5$ is valid if the distribution is concentrated on a narrow interval.
2. **Forgetting to normalize.** An unnormalized "distribution" that sums to 0.7 is not a valid PMF.
3. **Confusing $P(x)$ and $P(x \mid y)$.** Marginal and conditional answer different questions.
4. **Assuming independence without checking.** Correlated features violate naive Bayes but may still work as an approximation.
5. **Mixing discrete and continuous notation.** Use sums for PMFs, integrals for PDFs — never both on the same variable.

---

## Connection to Deep Learning

- **Input data** $\mathbf{x}$: random vector drawn from an unknown data distribution $p_{\text{data}}(\mathbf{x})$.
- **Labels** $y$: discrete (classification) or continuous (regression) random variables.
- **Model outputs** $\hat{y}$: deterministic function of $\mathbf{x}$ and $\theta$, but $\hat{y}$ is random through $\mathbf{x}$.
- **Dropout masks**: discrete random variables over neuron activation patterns.
- **Softmax outputs**: a PMF over class labels for each input.

Understanding random variables makes the probabilistic reading of every loss function in later chapters precise rather than hand-wavy.

---

## Key Takeaways

1. A random variable names possible outcomes; a distribution assigns probabilities.
2. Discrete variables use PMFs (sums); continuous variables use PDFs (integrals).
3. Joint, marginal, and conditional distributions are linked by the sum rule and Bayes' rule.
4. Independence and conditional independence simplify factorization — key for tractable models.
5. Deep learning data, labels, and even weights (Bayesian view) are random variables.

---

## Reflection Questions

1. Why can a PDF value exceed 1.0 while a PMF value cannot?
2. If $P(x, y) = P(x)\,P(y)$, what is $P(y \mid x)$?
3. How does the chain rule of probability relate to generating text one token at a time?
4. In a batch of 64 images, are the images independent? When might that assumption fail?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 3.2–3.7. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- [GLOSSARY: PMF](../../GLOSSARY.md#pmf) | [PDF](../../GLOSSARY.md#pdf) | [CDF](../../GLOSSARY.md#cdf)
- Course 2 — [Chapter 12: Quantifying Uncertainty](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/chapters/chapter-12-quantifying-uncertainty/README.md)

---

**Next:** [Section 3.3 — Common Distributions](./section-03-common-distributions.md)



