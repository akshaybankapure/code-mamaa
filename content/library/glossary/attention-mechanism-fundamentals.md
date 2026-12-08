---
title: Attention mechanism fundamentals
description: Understand query/key/value, dot‑product attention, scaling, and interview relevance for ML engineers.
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
PAGE:
An attention mechanism lets a model weigh different parts of an input when computing an output. It maps a set of queries, keys and values to a weighted sum of values, where the weights are derived from similarity between queries and keys.  

## Explanation  
In dot‑product attention, each query vector `q` is compared to every key vector `k` via a dot product: `score = q · k`. The scores are scaled by `1/√d_k` (where `d_k` is the key dimension) to keep gradients stable when `d_k` is large. A softmax over the scaled scores yields attention weights `α_i = exp(score_i / √d_k) / Σ_j exp(score_j / √d_k)`. The output is `∑_i α_i v_i`, a weighted sum of the value vectors.  

The scaling factor mitigates the effect of large dot products that would push the softmax into a near‑one-hot distribution, which slows learning. Without scaling, gradients can vanish or explode, especially in deep transformer stacks.  

## Example  
```python
import numpy as np

q = np.array([1, 0])          # query
k = np.array([[1, 0], [0, 1]])  # keys
v = np.array([[1, 2], [3, 4]])  # values
d_k = k.shape[1]

scores = q @ k.T              # [1, 0]
scaled = scores / np.sqrt(d_k)  # [0.7071, 0]
weights = np.exp(scaled) / np.sum(np.exp(scaled))  # [0.669, 0.331]
output = weights @ v          # [1.662, 2.662]
```
The query aligns with the first key, so the output leans toward the first value.  

## Why it matters in interviews  
Interviewers probe attention to gauge understanding of transformer internals, numerical stability, and efficient implementation. Questions often involve deriving the scaling factor, explaining softmax behaviour, or debugging attention outputs. Demonstrating clear reasoning about why scaling is needed shows depth beyond memorised formulas.  

## Related terms  
- **Self‑attention** – queries, keys, and values come from the same sequence.  
- **Multi‑head attention** – parallel attention layers with different projection matrices.  
- **Scaled dot‑product attention** – the standard form with `1/√d_k` scaling.  
- **Additive (Bahdanau) attention** – uses a feed‑forward network instead of dot product.  
- **Cross‑attention** – queries from one sequence attend to keys/values of another.  

## Frequently asked questions  
### What is the purpose of the softmax in attention?  
The softmax converts raw similarity scores into a probability distribution over keys, ensuring the weights sum to one and that the model can learn to focus on relevant parts of the input.  

### Why do we divide by `√d_k` instead of `d_k`?  
Dividing by `√d_k` keeps the variance of the scaled scores roughly constant as `d_k` grows, preventing the softmax from saturating and maintaining healthy gradients.  

### Can attention be implemented without softmax?  
Yes, variants like hard attention or sparse attention replace softmax with other normalisation schemes, but the standard transformer uses softmax for differentiability and stability.
