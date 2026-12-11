---
title: Sparse attention mechanisms in transformers
description: Learn how local, block‑sparse and linear attention reduce transformer cost, their math, code, interview angles and related concepts
track: llm-genai
updated: 2026-12-11
review: passed
---
Sparse attention mechanisms in transformers allow a token to attend only to a subset of other tokens, cutting the quadratic cost of full self‑attention.  
## Explanation  
In a standard transformer, each of the \(L\) tokens queries every other token, yielding \(O(L^2)\) time and memory. Local attention restricts a token’s query to a fixed window of width \(w\) around it, giving \(O(Lw)\) complexity. Block‑sparse attention partitions the sequence into blocks of size \(b\) and lets each block attend only to a few neighbouring blocks; the cost becomes \(O(Lb)\) with a small constant factor. Linear attention rewrites the attention operation as a kernel trick: \( \text{Attention}(Q,K,V) = \phi(Q)(\phi(K)^T V) \), where \(\phi\) is a feature map that approximates a positive‑definite kernel. This reduces the cost to \(O(Ld)\), linear in sequence length.  
## Example  
```python
import torch
L, d = 1024, 64
x = torch.randn(L, d)

# local attention with window 5
w = 5
attn = torch.zeros(L, L)
for i in range(L):
    start, end = max(0, i-w), min(L, i+w+1)
    attn[i, start:end] = torch.rand(end-start)
```
The mask `attn` has only \(2w+1\) non‑zero entries per row, so the forward pass touches \(L(2w+1)\) pairs instead of \(L^2\).  
## Why it matters in interviews  
Interviewers want to see if you can quantify the trade‑off between accuracy and efficiency, explain the math behind kernelised linear attention, and recognise when a sparse pattern is appropriate (e.g., long‑form text vs. short dialogue). Demonstrating a small implementation shows practical grasp.  
## Related terms  
- **Full self‑attention** – \(O(L^2)\) cost, all‑to‑all token interactions.  
- **Reformer** – uses locality‑sensitive hashing to approximate sparse attention.  
- **Longformer** – combines sliding‑window local attention with global tokens.  
- **Performer** – approximates softmax with random feature maps for linear attention.  
- **KV cache** – stores key‑value pairs across decoding steps to avoid recomputation.  
- **Prompt engineering fundamentals** – techniques to shape model input for better outputs.  
## Frequently asked questions  
### What is the main benefit of block‑sparse attention?  
It reduces memory and compute while preserving long‑range interactions between selected blocks, making it suitable for documents with topical coherence.  
### How does linear attention differ from kernelised attention?  
Linear attention is a specific form of kernelised attention where the kernel is chosen to factorise the softmax, enabling the \(O(Ld)\) complexity.  
### When would you choose local over block‑sparse attention?  
If the task relies heavily on local context (e.g., sentence‑level classification) and the sequence is very long, local attention offers the simplest and fastest reduction.
