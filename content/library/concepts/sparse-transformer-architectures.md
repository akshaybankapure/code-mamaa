---
title: Sparse Transformer Architectures
description: Learn how Longformer, Performer and related sparse transformer variants cut attention cost, their patterns, trade‑offs, and interview tips.
track: ml-system-design
updated: 2026-12-17
review: flagged
---
Sparse transformer architectures modify the vanilla self‑attention mechanism to avoid the quadratic `O(N²)` memory and compute that dominates standard Transformers when sequence length `N` grows. By enforcing structured sparsity or using kernel approximations, models such as Longformer and Performer can handle thousands to tens of thousands of tokens with linear or near‑linear cost, enabling long‑document processing, efficient retrieval, and lower latency inference.

## Intuition

Standard self‑attention lets every token attend to every other token, which is powerful but wasteful when most interactions are local or can be summarised. Human reading often focuses on a sliding window of context, and many tasks only need a few global cues (e.g., CLS token). Sparse transformers exploit this intuition: they keep dense attention where it matters (local neighbourhoods, special tokens) and replace the rest with cheaper operations (fixed‑pattern masks, low‑rank kernels). The result is a graph of attention edges that is far sparser than the complete graph, dramatically reducing the number of `Q·Kᵀ` products that must be computed.

## How it works

### 1. Sparse attention masks (Longformer, BigBird)

1. Define a binary mask `M ∈ {0,1}^{N×N}` where `M_{i,j}=1` if token `i` attends to token `j`.
2. Typical patterns:
   * **Sliding window**: each token attends to `w` tokens on each side.  
     `M_{i,j}=1` if `|i-j| ≤ w`.
   * **Global tokens**: a small set `G` (e.g., CLS, section headings) attends to all tokens and vice‑versa.  
     `M_{i,j}=1` if `i∈G` or `j∈G`.
   * **Random sparsity** (BigBird): add `r` random connections per row to improve theoretical expressivity.
3. Compute attention only on the masked entries:
   ```
   attn_i = softmax( (Q_i K_T) * M_i / sqrt(d) ) V
   ```
   where `*` denotes element‑wise multiplication with the mask.

Complexity drops to `O(N·w)` for sliding windows plus `O(|G|·N)` for globals, i.e. linear in `N` when `w` and `|G|` are constants.

### 2. Kernel‑based linearisation (Performer)

Performer replaces the softmax kernel with a positive‑definite feature map `φ(·)` that satisfies:

```
exp(Q_i·K_j / sqrt(d)) ≈ φ(Q_i)·φ(K_j)
```

A common choice is the random feature map:

```
φ(x) = exp(-||x||² / 2) * [cos(ω₁ᵀx), sin(ω₁ᵀx), …, cos(ω_mᵀx), sin(ω_mᵀx)] / sqrt(m)
```

where `ω_k` are i.i.d. Gaussian vectors and `m` is the number of features.

The attention computation becomes:

```
Z = φ(K)ᵀ V          # shape (m, d_v)
norm = φ(Q)ᵀ φ(K)    # shape (N, N) reduced to (N, m)·(m, N) = (N, N) but we never materialise it
output_i = (φ(Q_i)·Z) / (φ(Q_i)·φ(K_sum))
```

Because `φ(Q_i)·Z` is a dot product of size `m`, the overall cost is `O(N·m)`, linear in `N`. The denominator `φ(K_sum)=∑_j φ(K_j)` is computed once per layer.

### 3. Hybrid designs

Some systems combine a local window with Performer‑style global approximation, yielding `O(N·(w+m))`. This hybrid keeps strong local modelling while still providing a cheap global view.

## Worked example

Below is a minimal PyTorch‑style implementation of Longformer‑style sliding‑window attention for a sequence of length 1024 with window size `w=64`. The code demonstrates mask construction and the reduced‑complexity attention computation.

```python
import torch
import torch.nn.functional as F

def longformer_attention(Q, K, V, window=64, global_idx=None):
    """
    Q, K, V: tensors of shape (B, N, d)
    window: number of tokens on each side to attend to
    global_idx: list of positions that act as global tokens
    """
    B, N, d = Q.shape
    device = Q.device

    # 1. Build mask
    mask = torch.zeros(N, N, dtype=torch.bool, device=device)
    for i in range(N):
        start = max(i - window, 0)
        end   = min(i + window + 1, N)
        mask[i, start:end] = True

    if global_idx:
        mask[global_idx, :] = True          # globals attend to all
        mask[:, global_idx] = True          # all attend to globals

    # 2. Scaled dot‑product
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d ** 0.5)

    # 3. Apply mask (very large negative for masked entries)
    scores = scores.masked_fill(~mask, -1e9)

    # 4. Softmax and weighted sum
    attn = F.softmax(scores, dim=-1)
    out  = torch.matmul(attn, V)
    return out

# Dummy data
B, N, d = 2, 1024, 64
Q = torch.randn(B, N, d)
K = torch.randn(B, N, d)
V = torch.randn(B, N, d)

out = longformer_attention(Q, K, V, window=64, global_idx=[0, 511])
print(out.shape)   # (2, 1024, 64)
```

Running this on a single GPU uses roughly `2 × 1024 × (2·64+2)` ≈ `270 k` dot‑product operations per head, versus `~1 M` for full attention, a 4‑fold reduction in compute and memory.

## When to use it and trade‑offs

| Scenario                                   | Preferred variant | Memory / speed impact | Accuracy impact | Typical sequence length |
|--------------------------------------------|-------------------|-----------------------|-----------------|--------------------------|
| Long documents (legal, scientific)         | Longformer (window + globals) | O(N·w) linear, low GPU RAM | Slight drop vs full attention on tasks needing long‑range dependencies | 2 k–16 k |
| Retrieval‑augmented generation (dense retrieval) | Performer (kernel) | O(N·m) linear, constant extra memory | Near‑full‑attention when `m`≈256; may degrade on very fine‑grained token relations | 1 k–4 k |
| Mixed local‑global signals (e.g., code)   | Hybrid (window + Performer) | O(N·(w+m)) moderate | Often matches full attention on benchmarks | 4 k–8 k |
| Real‑time inference on edge devices        | Performer with low `m` | Very low latency, fits in <2 GB | Larger accuracy gap; may need distillation | ≤2 k |
| Training from scratch with limited compute | Longformer (pre‑trained checkpoints exist) | Faster per‑step, stable gradients | Benefits from existing checkpoints | ≤8 k |

Key trade‑offs:

* **Sparsity pattern design** – too small a window harms tasks that need broader context; too many globals increase cost linearly.
* **Kernel approximation error** – Performer’s error depends on `m`; larger `m` reduces variance but raises compute.
* **Implementation complexity** – custom masks require careful padding and batching; kernel methods need stable random feature generation.

## Common mistakes

1. **Forgetting to mask padding tokens** – unmasked padding can leak information across sequences, inflating attention scores.
2. **Choosing a window size that exceeds sequence length** – results in dense attention and defeats the purpose; guard with `min(window, N)`.
3. **Mismatched dimensions in kernel maps** – `φ(Q)` and `φ(K)` must share the same feature dimension `m`; a common bug is using different random seeds per batch.
4. **Assuming linear complexity guarantees speed** – on GPUs, small kernels may be memory‑bound; profiling is essential.
5. **Neglecting global token placement** – placing globals only at the start can bias the model; spread them across logical sections (e.g., paragraph headings).

## How interviewers test this

* **Conceptual question**: “Explain why vanilla self‑attention scales quadratically and how sparse transformers address this.”  
  *Strong answer*: mention `Q·Kᵀ` matrix size `N²`, memory blow‑up, and describe either a mask‑based sparsity pattern or a kernel linearisation, citing the resulting `O(N·w)` or `O(N·m)` complexity.
* **Design prompt**: “You need to build a model that reads 10 k‑token scientific papers on a single GPU. Which architecture would you pick and why?”  
  *Strong answer*: choose Longformer with a 256‑token window plus section‑level globals, explain trade‑offs, and reference that the pattern keeps local syntax while allowing document‑level aggregation.
* **Follow‑up**: “What are the pitfalls of using Performer on a language modelling task?” – discuss approximation variance, need for sufficient random features, and potential degradation on rare token interactions.
* **Coding snippet**: “Write a PyTorch function that creates a Longformer mask for a batch.” – expect correct broadcasting, handling of variable lengths, and efficient `torch.triu`/`torch.tril` usage.
* **Complexity analysis**: “Derive the time and space complexity of a sliding‑window attention with window `w`.” – answer `O(N·w)` time, `O(N·w)` space for the mask, plus `O(N·d)` for Q/K/V.

## Frequently asked questions

### How does the choice of window size affect model capacity?
A larger window increases the receptive field, allowing the model to capture longer dependencies at the cost of linear growth in compute and memory. Too small a window may miss cross‑sentence relations, leading to lower downstream performance.

### Can sparse attention be combined with multi‑query attention?
Yes. Multi‑query attention reduces the number of key/value projections, and sparsity masks or kernel maps can be applied on top, yielding additive savings in both parameter count and compute.

### Do sparse transformers require special pre‑training?
Not strictly, but pre‑training on long sequences helps the model learn to use global tokens effectively. Existing checkpoints (e.g., Longformer‑base) are often fine‑tuned rather than trained from scratch.

### How does Performer’s kernel approximation compare to exact softmax in terms of calibration?
The approximation can introduce bias in probability estimates, making the model slightly over‑confident. Post‑hoc temperature scaling or calibration techniques (see [Calibration of probabilistic language models](/library/glossary/calibration-language-models/)) can mitigate this.

### Is it safe to mix dense and sparse heads within the same layer?
Hybrid layers are common; one head may use a full attention matrix while others use sparse patterns. This can improve expressivity but increases implementation complexity and may require careful gradient balancing.
