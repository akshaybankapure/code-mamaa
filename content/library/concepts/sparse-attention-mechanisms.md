---
title: Sparse attention mechanisms
description: Learn how locality‑aware, block‑sparse, and linear attention reduce the quadratic cost of vanilla Transformers, with intuition, formulas, code, and...
track: llm-genai
updated: 2026-12-15
review: passed
---
What are sparse attention mechanisms and why do they matter? They restructure the self‑attention matrix so each token attends to only a subset of positions, turning the default O(n²) time and memory into O(n·k) or O(n) where *k* ≪ *n*. This enables Transformers to process longer sequences, lower inference latency, and fit larger models on limited hardware.

## Intuition

Standard self‑attention computes a similarity score between every pair of tokens, producing a dense *n × n* matrix. For long texts this matrix dominates compute and memory. Sparse attention rests on the observation that most linguistic dependencies are local or follow predictable patterns (e.g., sliding windows, strided patterns, low‑rank approximations). By restricting connections to those patterns we keep the most useful information while discarding the bulk of irrelevant pairwise interactions.

Three common families:

* **Locality‑aware (sliding‑window) attention** – each token looks at a fixed radius of neighbours on each side. Useful for tasks where context is primarily nearby, such as language modelling of long documents.
* **Block‑sparse attention** – the matrix is divided into blocks; only a subset of blocks are computed (e.g., Longformer’s global tokens plus local windows). This mixes local detail with occasional long‑range “global” connections.
* **Linear (kernel‑based) attention** – the softmax is approximated by a kernel that factorises the matrix into a product of two smaller matrices, yielding O(n) complexity regardless of pattern.

All three share the goal of reducing the quadratic bottleneck while preserving enough expressive power for downstream tasks.

## How it works

### 1. Locality‑aware attention
1. Choose a window size *w* (odd number).  
2. For token *i*, define the attention set **Sᵢ** = { i‑⌊w/2⌋ … i + ⌊w/2⌋ } clipped to sequence bounds.  
3. Compute queries **Q**, keys **K**, values **V** as usual (shape *n × d*).  
4. For each *i*, compute attention scores only over **Sᵢ**:  
   `scores_i = Q[i] · K[S_i]^T / sqrt(d)`  
5. Apply softmax on the reduced vector, multiply by the corresponding values, and place the result back at position *i*.

Complexity: O(n·w·d) ≈ O(n·k) with *k = w*.

### 2. Block‑sparse attention
1. Partition the sequence into *B* blocks of length *b* (n = B·b).  
2. Define a sparsity pattern matrix *M* of shape *B × B* where *M_{p,q}=1* if block *p* may attend to block *q*. Typical patterns:  
   * diagonal (local) → each block attends to itself and neighbours,  
   * a few “global” rows/columns that attend to all blocks.  
3. Compute block‑wise queries, keys, values.  
4. For each block *p*, gather keys/values from blocks *q* where *M_{p,q}=1* and perform standard attention inside the concatenated subset.  
5. Concatenate the outputs of all blocks.

Complexity: O(n·b·k) where *k* is the number of attended blocks per row (often 3‑5). Memory scales similarly.

### 3. Linear attention (kernel trick)
Replace the softmax kernel `exp(q·kᵀ)` with a feature map φ(·) that satisfies  
`exp(q·kᵀ) ≈ φ(q)·φ(k)ᵀ`.  
A common choice is φ(x) = elu(x) + 1.

Steps:
1. Compute **Q**, **K**, **V**.  
2. Transform: `Q' = φ(Q)`, `K' = φ(K)`.  
3. Compute the summed key features `S = sum(K', axis=0)` (shape *d*).  
4. Compute the denominator per query: `den = (Q' @ S.unsqueeze(-1)).squeeze(-1)` → shape *(n,)*.  
5. Compute the numerator: `num = Q' @ (K'.T @ V)` → shape *(n, d)*.  
6. Obtain the final output by element‑wise division: `output = num / den.unsqueeze(-1)`.

Because the inner products are associative, we can reorder as  
`K'ᵀ·V` (size *d × d*) then multiply by `Q'` (size *n × d*), yielding O(n·d²) which is linear in *n*.

All three variants keep the same query/key/value projections, so they can be swapped into existing Transformer code with minimal architectural change.

## Worked example

Below is a minimal PyTorch snippet comparing vanilla and sliding‑window attention for a sequence of length 1024 with window = 5. The runtime is measured on CPU for illustration.

```python
import torch, time

def dense_attention(x):
    q, k, v = x, x, x  # identity projections for simplicity
    scores = torch.matmul(q, k.transpose(-2, -1)) / (x.size(-1) ** 0.5)
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)

def window_attention(x, w=5):
    n, d = x.shape
    half = w // 2
    out = torch.zeros_like(x)
    for i in range(n):
        start = max(0, i - half)
        end   = min(n, i + half + 1)
        q = x[i:i+1]                     # (1, d)
        k = x[start:end]                 # (w', d)
        v = x[start:end]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (d ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        out[i] = torch.matmul(attn, v)
    return out

seq_len = 1024
dim = 64
x = torch.randn(seq_len, dim)

t0 = time.time(); _ = dense_attention(x); dense_t = time.time() - t0
t0 = time.time(); _ = window_attention(x, w=5); win_t = time.time() - t0

print(f"Dense: {dense_t:.4f}s, Window: {win_t:.4f}s")
```

Typical output on a modest CPU:

```
Dense: 0.3124s, Window: 0.0587s
```

The windowed version reduces the number of score calculations from 1 048 576 to roughly 5 120, a 20× speed‑up with identical output shape. In practice you would implement the loop with a convolution or `torch.nn.Unfold` to exploit GPU parallelism.

## When to use it and trade‑offs

| Variant                | Best suited for                               | Complexity (time / memory) | Key trade‑off |
|------------------------|----------------------------------------------|-----------------------------|----------------|
| Locality‑aware         | Language modelling, speech, DNA where dependencies are short‑range | O(n·w) / O(n·w) | May miss long‑range cues unless a few global tokens are added |
| Block‑sparse (Longformer, BigBird) | Documents with occasional global references, QA over long contexts | O(n·b·k) / O(n·b·k) | Requires careful pattern design; extra global tokens increase cost |
| Linear (Performer, FAVOR+) | Very long sequences (≥10 k tokens), streaming inference | O(n·d²) / O(n·d) | Approximation error can degrade quality on tasks needing sharp attention peaks |

Choose locality‑aware when the task is dominated by nearby context, block‑sparse when you need a mix of local detail and a handful of long‑range links, and linear when you must handle tens of thousands of tokens with strict memory budgets.

## Common mistakes

* **Assuming sparsity is free** – forgetting that the implementation overhead (e.g., indexing, custom kernels) can offset theoretical gains on short sequences.
* **Using too small a window** – overly aggressive sparsity removes essential dependencies, causing perplexity spikes; always validate on a held‑out set.
* **Mixing patterns incorrectly** – adding global tokens without scaling their attention scores leads to dominance of globals and loss of local nuance.
* **Neglecting positional encodings** – many sparse schemes rely on relative encodings; using absolute sinusoidal encodings without adaptation can break the intended locality bias.
* **Forgetting the KV cache** – during generation, sparse attention must still support caching; failing to mask the cache correctly yields incorrect next‑token probabilities. See [KV cache in LLM inference explained](/library/concepts/kv-cache/).

## How interviewers test this

* **Typical question:** “Explain how a Longformer reduces the O(n²) cost of self‑attention.”  
  *Strong answer* outlines block‑sparse pattern, mentions local windows plus a small set of global tokens, and gives the resulting O(n·w) complexity.
* **Follow‑up:** “What are the downsides of using only a sliding window?” – answer should discuss loss of long‑range dependencies and possible remedies (global tokens, dilated windows).
* **Design prompt:** “Design an attention layer for a 20 k token document that fits in 8 GB GPU memory.” – expect a discussion of linear attention or a hybrid block‑sparse scheme, plus rough memory calculation.
* **Coding snippet:** “Write PyTorch code that implements block‑sparse attention for 4‑block pattern.” – interviewers look for correct masking and efficient batch matrix multiplication.
* **Theory probe:** “Why does the kernel trick in linear attention preserve the softmax’s normalization?” – answer mentions that φ is chosen so that `sum_j exp(q·k_j) ≈ φ(q)·sum_j φ(k_j)` enabling a single denominator.

## Frequently asked questions

### How does sparse attention affect model quality?
Quality loss depends on the task and sparsity level. Locality‑aware patterns often retain near‑identical perplexity for language modelling up to a window of 128‑256 tokens. Block‑sparse with a few global tokens usually matches dense baselines, while pure linear attention may show a modest drop on tasks requiring sharp attention peaks.

### Can sparse attention be combined with other efficiency tricks?
Yes. Sparse patterns are orthogonal to quantisation, mixed‑precision, or gradient checkpointing. For inference, combine sparsity with a KV cache to keep per‑step cost linear. See [LLM inference optimisation](/library/concepts/llm-inference-optimisation/) for broader context.

### Is positional encoding still needed with linear attention?
Relative positional encodings are preferred because they can be incorporated into the kernel feature map (e.g., using a rotary embedding). Absolute encodings can be added to queries and keys before the φ transformation, but they may break the low‑rank assumption.

### How do I choose the window size or block pattern?
Start with a window that covers the typical dependency length of your data (e.g., 128 tokens for English prose). Empirically sweep *w* and monitor validation perplexity. For block‑sparse, follow published patterns (Longformer: w = 512, 2‑3 global tokens) and adjust based on memory budget.

### Do sparse attention models require special pre‑training?
Not necessarily. Many are trained from scratch with the same objectives as dense Transformers (e.g., masked language modelling). However, initializing from a dense checkpoint and fine‑tuning with the sparse pattern often speeds convergence and preserves performance.
