---
title: KV cache in LLM inference explained
description: Learn why LLM inference caches key/value tensors, how the KV cache is built, memory costs, prefill vs decode, paged and multi‑query attention, and practical...
track: llm-genai
updated: 2026-12-08
review: passed
---
What the KV cache does is store the attention keys and values produced for each token during generation so the model can reuse them when predicting the next token. This avoids recomputing the entire transformer stack for every step, cutting latency from O(N²) to O(N) per token and making real‑time LLM serving feasible.

## Intuition  

In an autoregressive transformer each layer computes three matrices per token: queries **Q**, keys **K**, and values **V**. During decoding the query for the new token must attend to every previous token, but the keys and values of those earlier tokens never change. If we recompute **K** and **V** for the whole prefix at every step we waste compute and memory. The KV cache is simply a buffer that holds the already‑computed **K** and **V** tensors, indexed by position, so that each new step only needs to compute the fresh **Q**, **K**, **V** for the current token and then perform the attention dot‑product against the cached prefix.

Think of the cache like a sliding‑window data structure: the window grows as we generate tokens, and each new token slides the window forward. The cache enables O(1) amortised cost per token for the key/value look‑ups while keeping the quadratic attention cost limited to the current query length.

## How it works  

1. **Prefill (prompt processing)**  
   * Input sequence length = *Lₚ*.  
   * For each layer *ℓ* we compute full **Q**, **K**, **V** tensors of shape *(Lₚ, h, dₖ)* where *h* is the number of heads and *dₖ* the per‑head dimension.  
   * The **K** and **V** tensors are written into the KV cache at positions `0 … Lₚ‑1`. No cache reads are needed yet.

2. **Decode (generating token *t*)**  
   * Compute **Qₜ**, **Kₜ**, **Vₜ** for the new token only (shape *(1, h, dₖ)*).  
   * Append **Kₜ**, **Vₜ** to the cache at position `Lₚ + t‑1`.  
   * For each head, compute attention scores:  
     `scores = Qₜ @ K_cache.T / sqrt(dₖ)`   (shape *(1, Lₚ + t)*).  
   * Apply softmax, multiply by `V_cache` to obtain the context vector.  
   * Feed the context through the rest of the transformer layer to produce the next token logits.

3. **Memory formula**  
   * Let *B* be batch size, *Lₘₐₓ* the maximum generation length, *h* heads, *dₖ* per‑head dimension, and *dtype* size *s* (e.g., 2 bytes for `float16`).  
   * KV cache size per layer = `B * (Lₚ + Lₘₐₓ) * h * dₖ * s * 2` (factor 2 for both K and V).  
   * Example: batch = 1, Lₚ = 256, Lₘₐₓ = 512, h = 12, dₖ = 64, s = 2 bytes →  
     `1 * 768 * 12 * 64 * 2 * 2 = 2,359,296 bytes ≈ 2.25 MiB` per layer.

4. **Paged attention**  
   * When the cache would exceed GPU memory, it is split into fixed‑size pages (e.g., 64‑token blocks).  
   * Only the most recent pages are kept on‑device; older pages are swapped to host RAM or SSD.  
   * During attention, the query multiplies against each resident page sequentially; the cost remains linear in total length but latency grows with page‑swap overhead.

5. **Multi‑query and grouped‑query attention**  
   * Standard multi‑head attention uses distinct **K**/**V** per head.  
   * **Multi‑query attention (MQA)** shares a single **K**, **V** across all heads while keeping per‑head **Q**. Cache size drops by a factor of *h* because only one pair of **K**, **V** needs storing.  
   * **Grouped‑query attention (GQA)** groups heads into *g* groups, each sharing **K**, **V** within the group. Cache size scales with *g* instead of *h*.  
   * The attention score computation becomes `scores = Q @ K_shared.T / sqrt(dₖ)` for each head, followed by the same softmax.

6. **Cache eviction**  
   * Strategies:  
     - **FIFO**: drop the oldest page when memory limit is reached. Simple but may discard useful long‑range context.  
     - **Relevance‑based**: compute a cheap importance metric (e.g., norm of **K**) and evict low‑impact pages. More complex, requires extra bookkeeping.  
   * Eviction trades memory for potential loss in model quality, especially for tasks that rely on distant context (e.g., code completion with long files).

## Worked example  

```python
import torch, math

# tiny transformer config
B, L_prompt, L_max = 1, 4, 3
heads, d_k = 2, 8
dtype = torch.float16

# simulate KV cache as a list of tensors per layer
cache_K = []   # shape (seq_len, heads, d_k)
cache_V = []

# ---------- prefill ----------
x = torch.randn(B, L_prompt, heads * d_k, dtype=dtype)  # dummy embeddings
# linear projection to K and V (here we just split the tensor)
K = x.view(B, L_prompt, heads, d_k)
V = x.clone().view(B, L_prompt, heads, d_k)

cache_K.append(K.squeeze(0))   # (L_prompt, heads, d_k)
cache_V.append(V.squeeze(0))

# ---------- decode step ----------
new_token = torch.randn(B, 1, heads * d_k, dtype=dtype)
Q = new_token.view(B, 1, heads, d_k)          # (1, heads, d_k)
K_new = new_token.view(B, 1, heads, d_k)      # reuse same projection for demo
V_new = new_token.clone().view(B, 1, heads, d_k)

# append to cache
cache_K[0] = torch.cat([cache_K[0], K_new.squeeze(0)], dim=0)  # (L_prompt+1, heads, d_k)
cache_V[0] = torch.cat([cache_V[0], V_new.squeeze(0)], dim=0)

# attention for each head
seq_len = cache_K[0].size(0)
attn_out = []
for h in range(heads):
    q = Q[0, 0, h]                     # (d_k)
    k = cache_K[0][:, h, :]            # (seq_len, d_k)
    v = cache_V[0][:, h, :]            # (seq_len, d_k)
    scores = torch.matmul(q, k.T) / math.sqrt(d_k)   # (seq_len)
    probs = torch.softmax(scores, dim=0)
    context = torch.matmul(probs, v)   # (d_k)
    attn_out.append(context)

attn_out = torch.stack(attn_out, dim=0)  # (heads, d_k)
print("Context shape:", attn_out.shape)
```

The script shows how the cache grows after the prefill and a single decode step, then uses the cached **K**, **V** for attention. Memory usage can be measured with `cache_K[0].element_size() * cache_K[0].numel()`.

## When to use it and trade‑offs  

| Scenario                              | Use KV cache? | Reasoning                                                                                 |
|--------------------------------------|---------------|-------------------------------------------------------------------------------------------|
| Real‑time chat bots (latency‑critical) | ✅            | Reduces per‑token compute from O(N²) to O(N), keeping response time sub‑second.          |
| Batch inference of many short prompts | ❌            | Overhead of allocating and managing cache outweighs savings for < 10 tokens.            |
| Long‑context generation (> 2 k tokens) | ✅ (paged)    | Enables generation beyond GPU memory, at the cost of extra page‑swap latency.           |
| Multi‑query or grouped‑query models   | ✅            | Smaller cache footprint; ideal for serving many concurrent requests on limited RAM.     |
| Training (teacher forcing)            | ❌            | Training recomputes K/V each step; caching would break gradient flow and increase memory. |

## Common mistakes  

* **Recomputing K/V for the prefix** – forgetting to read from the cache leads to O(N²) latency even though the cache exists.  
* **Mismatched dimensions** – cache is usually stored as `(seq_len, heads, d_k)`. Mixing batch dimension or flattening heads causes shape errors during attention.  
* **Ignoring dtype** – storing cache in `float32` doubles memory usage; most serving stacks use `float16` or `bfloat16`.  
* **Evicting too aggressively** – dropping pages before the model has attended to them can cause sudden drops in perplexity; monitor quality after eviction.  
* **Using MQA without adjusting projection layers** – MQA requires a single linear layer for K and V; keeping per‑head projections wastes memory and breaks the shared cache assumption.

## How interviewers test this  

* **Typical question**: “Explain why LLM inference uses a KV cache and derive its memory cost.”  
  *Strong answer*: Define K/V, describe prefill vs decode, give the formula `B * (Lₚ+Lₘₐₓ) * h * dₖ * s * 2`, and mention that only the new token’s Q is recomputed each step.  
* **Follow‑up**: “What is multi‑query attention and how does it affect cache size?” – answer with shared K/V across heads, reducing cache by factor *h*.  
* **Scenario question**: “You have a 70 GB GPU and need to serve a 4‑k token context model. What would you do?” – discuss paged attention, page size selection, and possible eviction policies.  
* **Complexity question**: “Compare the asymptotic compute per token with and without a KV cache.” – state O(N) vs O(N²) and relate to real‑world latency.  
* **Edge case**: “How would you handle variable‑length prompts in a batched server?” – mention padding, separate caches per batch element, or using a packed representation.

Interviewers look for clear articulation of the cache’s purpose, correct formulas, awareness of memory‑vs‑quality trade‑offs, and the ability to extend the idea to MQA/GQA and paged attention.

## Frequently asked questions  

### How does the KV cache differ from simply storing hidden states?  
Hidden states are the outputs of each transformer layer; the cache stores only the projected keys and values, which are smaller (per‑head dimension) and sufficient for attention computation.  

### Can the KV cache be used during fine‑tuning?  
Generally no; fine‑tuning requires gradients flowing through K and V, so they must be recomputed each step. Caching is a inference‑only optimisation.  

### What is the impact of cache precision on model quality?  
Using `float16` or `bfloat16` typically incurs < 0.1 perplexity increase for most LLMs, while halving memory. Quantised caches (int8) can degrade quality more noticeably.  

### Does paged attention change the attention score distribution?  
No, the mathematical operation is identical; paging only affects where the data resides. However, page‑swap latency can introduce jitter in response time.  

### How does KV cache interact with the sliding window pattern?  
A sliding window can be implemented on top of the KV cache by evicting the oldest page once the window length exceeds a threshold, effectively limiting the context length while keeping the cache structure unchanged.  

### Is KV caching relevant for encoder‑only models?  
Encoder‑only models (e.g., BERT) are not autoregressive, so they do not repeatedly query the same prefix; caching offers little benefit except in special cases like masked language modeling with incremental decoding.
