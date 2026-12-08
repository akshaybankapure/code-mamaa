---
title: Attention mechanism explained
description: Learn the fundamentals of scaled dot‑product attention, including queries, keys, values, scaling, masking, multi‑head design and computational trade‑offs.
track: deep-learning
updated: 2026-12-08
review: passed
---
It is the core operation that lets a model weigh the relevance of each token to every other token, enabling context‑aware representations that power transformers, LLMs, and many sequence‑to‑sequence tasks.

## Intuition

Imagine reading a sentence and asking, “Which previous words help me understand the current word?” Each word emits a *query* (what it seeks) and a set of *keys* (what each word offers). The attention score measures similarity between query and key; higher similarity means the value associated with that key should contribute more to the current representation. Scaling prevents large dot products from saturating the softmax, and masking blocks future tokens in autoregressive generation. Multi‑head attention repeats this process in parallel subspaces, letting the model capture different relational patterns simultaneously.

## How it works

1. **Linear projections**  
   For an input matrix `X ∈ ℝ^{L×d_model}` (L = sequence length), three learned weight matrices produce queries, keys and values:  
   `Q = X W_Q`, `K = X W_K`, `V = X W_V` where `W_* ∈ ℝ^{d_model×d_k}` (or `d_v` for V).  

2. **Scaled dot‑product**  
   Compute raw scores: `S = Q K^T`.  
   Scale: `S_scaled = S / sqrt(d_k)`. The divisor `sqrt(d_k)` keeps the variance of the dot product stable as `d_k` grows, avoiding softmax saturation.

3. **Masking (optional)**  
   For causal language models, add a large negative number (e.g., `-1e9`) to positions that should be ignored:  
   `S_masked = S_scaled + mask`. The mask is a triangular matrix with zeros on the allowed side and `-inf` elsewhere.

4. **Softmax**  
   Convert scores to probabilities:  
   `A = softmax(S_masked)_i = exp(S_masked_i) / sum_j exp(S_masked_j)`.  
   Each row of `A` sums to 1 and represents the attention distribution for a query token.

5. **Weighted sum**  
   Multiply the attention matrix by the values:  
   `Z = A V`.  
   `Z ∈ ℝ^{L×d_v}` contains the context‑aware token embeddings.

6. **Multi‑head**  
   Split the model dimension into `h` heads: `d_k = d_v = d_model / h`.  
   Perform steps 1‑5 independently for each head, yielding `Z_1 … Z_h`.  
   Concatenate and apply a final linear projection:  
   `Output = concat(Z_1,…,Z_h) W_O`.

**Computational cost**  
- Single‑head: `O(L^2 d_k)` for the `QK^T` product and `O(L^2)` for softmax.  
- Multi‑head multiplies the constant by `h` but keeps total `d_model` fixed, so cost ≈ `O(L^2 d_model)`.  
- Memory grows with `L^2` due to the attention matrix, which becomes the dominant factor for long sequences.

## Worked example

```python
import torch
import torch.nn.functional as F

# tiny example: sequence length 4, model dim 8, 2 heads
L, d_model, h = 4, 8, 2
d_k = d_v = d_model // h

x = torch.arange(L * d_model, dtype=torch.float32).view(L, d_model)

W_Q = torch.randn(d_model, d_k)
W_K = torch.randn(d_model, d_k)
W_V = torch.randn(d_model, d_v)
# For the single‑head illustration we use a weight of shape (d_v, d_model)
W_O = torch.randn(d_v, d_model)

# linear projections
Q = x @ W_Q          # (4,4)
K = x @ W_K          # (4,4)
V = x @ W_V          # (4,4)

# scaled dot‑product
scores = Q @ K.T / (d_k ** 0.5)   # (4,4)

# causal mask
mask = torch.triu(torch.full_like(scores, float('-inf')), diagonal=1)
scores = scores + mask

# softmax
attn = F.softmax(scores, dim=-1)  # (4,4)

# weighted sum
Z = attn @ V                      # (4,4)

# single‑head output (no concatenation needed here)
output = Z @ W_O                  # (4,8)
print(output)
```

The snippet builds queries, keys, values from a toy tensor, applies scaling, adds a causal mask, computes softmax, and finally produces the attended output. Changing `L` to 512 or more will illustrate the quadratic memory growth.

## When to use it and trade‑offs

| Scenario                              | Use scaled dot‑product attention | Trade‑off |
|---------------------------------------|----------------------------------|-----------|
| Standard transformer encoder          | Yes (full self‑attention)        | O(L²) memory, good for moderate L |
| Autoregressive language modelling     | Yes (causal self‑attention)      | Requires masking, same quadratic cost |
| Very long documents (L > 4k)          | Consider sparse / linearised variants | Full attention becomes prohibitive |
| Real‑time inference on edge devices    | Usually no; replace with convolution or low‑rank attention | Lower latency, reduced expressiveness |
| Multi‑modal fusion (e.g., vision‑language) | Multi‑head helps capture heterogeneous relations | More parameters, higher compute |

## Common mistakes

* **Omitting the scaling factor** – leads to extremely peaked softmax, causing gradient vanishing.  
* **Applying softmax before masking** – the mask must be added to the logits, not to the probabilities.  
* **Mismatched dimensions across heads** – `d_model` must be divisible by the number of heads; otherwise concatenation fails.  
* **Re‑using the same projection matrices for queries and keys** – acceptable in some architectures but changes the symmetry of attention; be explicit.  
* **Neglecting numerical stability** – use `torch.nn.functional.softmax` which internally subtracts the max logit; manual implementations should do the same.

## How interviewers test this

* **Conceptual question** – “Explain scaled dot‑product attention and why we divide by sqrt(d_k).” A strong answer mentions variance control and softmax saturation.  
* **Derivation** – “Write the formula for the attention output given Q, K, V.” Expect the candidate to state `softmax(QK^T / sqrt(d_k)) V`.  
* **Complexity probe** – “What is the time and memory complexity with respect to sequence length?” Look for `O(L² d_model)` and discussion of quadratic bottleneck.  
* **Design scenario** – “How would you modify attention for a 10 k token document?” Good answers reference sliding‑window pattern, sparse attention, or linear‑complexity alternatives.  
* **Implementation snippet** – “Write Python code that computes a single‑head attention matrix.” Candidates should show projection, scaling, masking, softmax, and weighted sum.  
* **Follow‑ups** – “Why do we need multi‑head attention?” – answer should cover subspace diversity and richer relational modeling.  

## Frequently asked questions

### What is the purpose of the scaling factor `sqrt(d_k)`?

It normalises the variance of the dot product. Without scaling, as `d_k` grows the raw scores become large, pushing the softmax into saturation where gradients vanish. Dividing by `sqrt(d_k)` keeps the distribution of logits roughly unit‑variance.

### How does masking differ for encoder vs. decoder attention?

Encoder self‑attention uses a full mask (all positions attend to all others). Decoder self‑attention adds a causal mask to prevent a token from seeing future tokens. Cross‑attention (decoder‑to‑encoder) typically has no mask because the encoder sequence is fully known.

### Why split attention into multiple heads instead of a single larger head?

Multiple heads allow the model to attend to different representation subspaces simultaneously. Each head learns its own query/key/value projections, capturing patterns like syntactic relations in one head and semantic similarity in another.

### Can attention be computed without the explicit `L × L` matrix?

Yes. Techniques such as linearised attention, kernel‑based approximations, or the sliding‑window pattern compute attention in `O(L)` or `O(L log L)` time and memory, trading exactness for scalability.

### How does the KV cache help during inference?

During autoregressive generation, keys and values for previously generated tokens are stored in a cache. At each step only the new query is multiplied with the cached `K` and `V`, avoiding recomputation of the full `QK^T` matrix. See [KV cache in LLM inference explained](/library/concepts/kv-cache/).
