# Section 10.8: Recursive Neural Networks

> **Source:** *Deep Learning* — Goodfellow, Bengio & Courville, Chapter 10.6  
> **Prerequisites:** [Section 10.1](./section-01-unfolding-computational-graphs.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md) | **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## The Core Idea

**Recurrent** networks unfold over a **chain** — sequence position $t$ to $t+1$. **Recursive** networks generalize to **tree-structured** computation graphs (Pollack, 1990). Instead of a fixed left-to-right order, child representations are combined at internal nodes until a root produces a sentence-level or subtree-level output.

Goodfellow warns: do **not** abbreviate "recursive neural network" as "RNN" — that acronym means [recurrent neural network](../../GLOSSARY.md#recurrent-neural-network-rnn).

---

## Chain vs Tree

| Structure | Graph | Typical data |
|-----------|-------|--------------|
| Recurrent | Chain | Time series, text as sequence |
| Recursive | Tree | Parse trees, nested expressions |

For sequence length $\tau$, recurrent depth grows as $O(\tau)$ compositions of nonlinearities. A balanced binary recursive tree achieves depth $O(\log \tau)$ — potentially better [long-term dependency](../../GLOSSARY.md#vanishing-gradient) paths for hierarchical structure.

---

## Standard Recursive Computation

Given binary tree nodes with children $\mathbf{c}_1, \mathbf{c}_2$:

$$
\mathbf{p} = f\big(V\mathbf{c}_1, W\mathbf{c}_2, U\mathbf{x}\big)
$$
> **Readable form:** Parent representation = shared function of left child, right child, and optional node input — same $V, W, U$ at every node (parameter sharing across tree positions).

For supervised sentence classification, root output $\mathbf{o}$ predicts label $y$ for the whole sequence (Fig. 10.14). The same weights compose meaning bottom-up — analogous to how [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn) share weights across time.

**Common $f$:** concatenate children and apply affine + nonlinearity:

$$
\mathbf{p} = \tanh\big(W_L \mathbf{c}_1 + W_R \mathbf{c}_2 + \mathbf{b}\big)
$$
> **Readable form:** Parent = tanh of weighted left child plus weighted right child plus bias.

---

## Applications

Goodfellow cites successful uses:

- **Structured data** as neural inputs (Frasconi et al., 1997, 1998)
- **NLP** with parse trees (Socher et al., 2011a,c, 2013a) — sentiment per phrase
- **Computer vision** on segmentation hierarchies (Socher et al., 2011b)

Recursive nets support **compositionality**: meaning of "not very good" built from subtrees "very good" and "not + phrase."

---

## Choosing the Tree Structure

**Open problem** (Bottou, 2011): ideal tree structure may be **data-dependent**.

| Strategy | Description |
|----------|-------------|
| Fixed balanced binary | Independent of input; simple |
| NLP parse tree | External parser (Socher et al.) |
| Learned structure | Model discovers tree — research frontier |

Parse-tree guidance works when linguistic syntax aligns with semantic composition. For code or math, trees may follow grammar rules.

---

## Variants Beyond Standard Neurons

Frasconi et al. associate inputs/targets with **individual tree nodes** — not only root prediction. Socher et al. (2013a) use **tensor** and bilinear forms to model relationships between embedded concepts (Weston et al., 2010; Bordes et al., 2012) — richer than affine concat when children interact multiplicatively.

---

## Recursive vs Recurrent for Sentences

A sentence of $\tau$ words can be processed either way:

| Approach | Order | Depth | Inductive bias |
|----------|-------|-------|----------------|
| Left-to-right [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) | Linear | $O(\tau)$ | Sequential reading |
| Parse-tree recursive | Syntactic | $O(\log \tau)$ balanced | Hierarchical phrases |

Neither dominates universally — parse quality and task matter. Modern NLP often uses [Transformers](../../GLOSSARY.md#transformer) that learn soft structure without explicit trees.

---

## Intuition: Diagramming a Sentence

School grammar: diagram sentences by nesting clauses. Recursive nets **compute** the same way — adjective + noun form a noun phrase; noun phrase + verb form a clause. Each merge uses the same "composition rule" ($W_L, W_R, b$), like an [RNN](../../GLOSSARY.md#recurrent-neural-network-rnn) reuses $W$ at each time step.

---

## NumPy: Binary Recursive Composition

```python
import numpy as np

def compose(c_left, c_right, W_L, W_R, b):
    """Binary tree node: parent from two children."""
    return np.tanh(W_L @ c_left + W_R @ c_right + b)

def recursive_forward(tree, leaf_embeddings, W_L, W_R, b):
    """
    tree: nested tuple — e.g. (('the', 'cat'), 'sat')
    leaf_embeddings: dict str -> vector
    """
    if isinstance(tree, str):
        return leaf_embeddings[tree]
    left, right = tree
    c_l = recursive_forward(left, leaf_embeddings, W_L, W_R, b)
    c_r = recursive_forward(right, leaf_embeddings, W_L, W_R, b)
    return compose(c_l, c_r, W_L, W_R, b)

# 4-word sentence: ((the cat) (sat down))
dim = 6
np.random.seed(3)
W_L = 0.01 * np.random.randn(dim, dim)
W_R = 0.01 * np.random.randn(dim, dim)
b = np.zeros(dim)

vocab = ['the', 'cat', 'sat', 'down']
emb = {w: np.random.randn(dim) * 0.1 for w in vocab}

tree = (('the', 'cat'), ('sat', 'down'))
root = recursive_forward(tree, emb, W_L, W_R, b)
print("Root representation shape:", root.shape)
print("Root norm:", np.linalg.norm(root).round(4))
```

---

## NumPy: Sentiment at Every Node

```python
def recursive_with_labels(tree, emb, W_L, W_R, b, W_out, c_out):
    """Return (representation, sentiment_logit) at each node."""
    if isinstance(tree, str):
        h = emb[tree]
        return h, (W_out @ h + c_out)

    left, right = tree
    h_l, s_l = recursive_with_labels(left, emb, W_L, W_R, b, W_out, c_out)
    h_r, s_r = recursive_with_labels(right, emb, W_L, W_R, b, W_out, c_out)
    h = compose(h_l, h_r, W_L, W_R, b)
    s = W_out @ h + c_out
    return h, {'node': s, 'left': s_l, 'right': s_r}

W_out = 0.01 * np.random.randn(1, dim)
c_out = np.zeros(1)
_, sentiments = recursive_with_labels(tree, emb, W_L, W_R, b, W_out, c_out)
print("Root sentiment logit:", float(sentiments['node']))
```

Socher et al. predicted sentiment at **all phrases** — not only the root.

---

## Worked Example: Depth Comparison

Sequence length $\tau = 8$ words.

| Structure | Compositions to root |
|-----------|----------------------|
| Chain RNN | 7 |
| Balanced binary tree | $\lceil \log_2 8 \rceil = 3$ |

Shorter gradient paths between distant leaves **through the tree** — but only if those leaves share a low common ancestor. Words in distant branches still interact only at root — path length 3 here vs 7 in chain.

---

## Limitations

1. **Tree acquisition** — wrong parse → wrong composition.
2. **Non-syntactic dependencies** — coreference may span non-adjacent branches.
3. **Batching** — irregular trees complicate minibatching vs fixed-length [RNNs](../../GLOSSARY.md#recurrent-neural-network-rnn).
4. **Superseded for many NLP tasks** — pre-trained Transformers dominate without explicit parses.

Recursive nets remain instructive for **structured prediction** and understanding compositionality.

---

## Common Mistakes

1. **Calling recursive nets "RNNs"** — ambiguous; say "recursive" or "recurrent" explicitly.
2. **Using left-branching chain tree** — reduces to sequential RNN; loses logarithmic depth benefit.
3. **Different weights per node** — breaks sharing; defeats generalization across tree positions.
4. **Ignoring parse errors** — garbage tree in, garbage representation out.
5. **Expecting recursive nets to replace seq2seq** — translation typically uses recurrent encoder-decoder, not parse trees.

---

## Connections

| Topic | Link |
|-------|------|
| Recurrent chains | [Section 10.1](./section-01-unfolding-computational-graphs.md) |
| Long-term dependencies | [Section 10.2](./section-02-vanishing-and-exploding-gradients.md) |
| Encoder-decoder (flat seq) | [Section 10.6](./section-06-encoder-decoder-sequence-models.md) |
| Constituency / parsing | [Course 2, NLP chapters](https://github.com/Collaborative-ai/ai-academy-artificial-intelligence-modern-approach/blob/main/README.md) |
| Compositionality in embeddings | [Course 1, Chapter 13](https://github.com/Collaborative-ai/ai-academy-applied-ml-engineering/blob/main/chapters/chapter-13-natural-language-processing/README.md) |

---

## Key Takeaways

1. Recursive nets generalize recurrence from chains to trees.
2. Parameter sharing applies across tree nodes — same composition function everywhere.
3. Balanced trees yield $O(\log \tau)$ depth vs $O(\tau)$ for chains.
4. Parse trees provide structure for NLP; learning trees remains open.
5. Tensor/bilinear variants model richer child interactions than concat + tanh.

---

## Reflection Questions

1. When does a parse tree hurt rather than help representation learning?
2. How does gradient path length differ between RNN and balanced recursive net for distant words?
3. Why might recursive nets batch less efficiently than RNNs?
4. What does parameter sharing mean on a tree vs on a chain?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10.6. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- Pollack, J. B. (1990). Recursive distributed representations. *Artificial Intelligence*.
- Socher, R., et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. *EMNLP*.
- Bottou, L. (2011). From machine learning to machine reasoning. *arXiv:1102.1808*.

---

**Previous:** [Section 10.7 — Attention Mechanism Preview](./section-07-attention-mechanism-preview.md)  
**Next:** [Section 10.9 — Practical Sequence Training](./section-09-practical-sequence-training.md)
