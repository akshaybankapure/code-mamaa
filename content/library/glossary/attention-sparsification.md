---
title: Attention sparsification techniques for long‑sequence transformers
description: Learn how sparse‑max, top‑k, and linear‑time attention reduce quadratic cost in long‑sequence transformers, with formulas, code, and interview relevance
track: ml-system-design
updated: 2026-12-13
review: flagged
---
Attention sparsification techniques for long‑sequence transformers

Attention sparsification reduces the quadratic complexity of standard self‑attention by limiting the number of query‑key interactions that are computed. Sparse‑max selects the most relevant keys per query by a threshold on the attention logits, top‑k keeps only the k largest logits for each query, and linear‑time variants (e.g. Performer, Linformer) approximate the softmax with kernel tricks or low‑rank projections to achieve O(n) scaling.

## Explanation  
In vanilla self‑attention, each of the n queries attends to all n keys, giving O(n²) time and memory. Sparse‑max applies a hard threshold τ to the logits z_{ij} = q_i·k_j / √d, zeroing out values below τ before softmax. Top‑k keeps only the k largest logits per query, yielding a sparse attention matrix with at most nk non‑zero entries. Linear‑time attention replaces the softmax with a kernel K such that softmax(z) ≈ K(q)·K(k)ᵀ, allowing the attention to be computed as a series of matrix multiplications of size O(n·d) instead of O(n²).

## Example  
```python
import torch
import torch.nn.functional as F

q = torch.randn(4, 64)   # 4 queries
k = torch.randn(10, 64)  # 10 keys
v = torch.randn(10, 32)  # 10 value vectors

# Top‑k with k=3
logits = q @ k.t() / (64**0.5)
topk_vals, topk_idx = torch.topk(logits, 3, dim=1)
mask = torch.zeros_like(logits).scatter_(1, topk_idx, 1)
attn = F.softmax(mask * logits, dim=1)
output = attn @ v
```
Here each query attends to only three keys, reducing the number of multiplications from 4×10 to 4×3.

## Why it matters in interviews  
Interviewers often ask how to scale transformers to long documents or real‑time streams. Demonstrating knowledge of sparse‑max, top‑k, and linear‑time attention shows understanding of both algorithmic complexity and practical deployment constraints. It also signals familiarity with recent research such as the Performer or Linformer, which is valuable for roles focused on ML system design.

## Related terms  
- **Sparse Transformer Architectures** – overall family of models that use sparse attention patterns.  
- **Linear‑Time Attention** – techniques that approximate softmax to achieve O(n) scaling.  
- **Scaling Laws for Neural Language Models** – empirical rules relating model size to performance.  
- **Model Compression via Structured Pruning** – removing entire neurons or heads to reduce compute.  
- **Quantised Inference for Large Language Models** – reducing precision to speed up inference.  
- **Model Deployment Pipelines for ML Systems** – end‑to‑end workflows that include attention optimisation.  

### Frequently asked questions  
#### What is the trade‑off between sparsity and accuracy?  
Increasing sparsity (e.g., smaller k in top‑k) reduces compute but can hurt performance if important keys are discarded. Empirical studies show a sweet spot where 5–10% sparsity yields negligible loss on many benchmarks.  

#### How does sparse‑max differ from top‑k?  
Sparse‑max thresholds logits globally, potentially zeroing many values per query, whereas top‑k guarantees exactly k non‑zeros per query regardless of logit magnitude.  

#### Are there hardware benefits to sparse attention?  
Yes, sparse matrices enable efficient GPU kernels and reduce memory bandwidth. Some libraries expose sparse tensor APIs that can be leveraged for faster inference.
