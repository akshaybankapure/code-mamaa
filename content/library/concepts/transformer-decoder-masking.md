---
title: Transformer decoder attention masking patterns
description: Learn why transformer decoder masks are essential, how causal, padding and future‑token masks are built, and how to implement them efficiently for interview...
track: deep-learning
updated: 2026-12-13
review: flagged
---
Transformer decoders generate each output token by attending only to allowed positions in the input sequence. Masking enforces causality, hides padded entries, and optionally blocks future tokens during training tricks such as teacher‑forcing. Without correct masks the model can leak information, leading to invalid probability estimates and poor generalisation.

## Intuition  

In a decoder the self‑attention matrix has shape **T × T**, where *T* is the target length. Each row *i* contains the attention weights that the model uses to produce token *i*.  

* **Causal (look‑ahead) mask**: token *i* must not see tokens *j > i*. This preserves the autoregressive property required for generation.  
* **Padding mask**: real sequences are padded to a common length; padded positions should contribute zero attention so they do not affect the context.  
* **Future‑token mask** (optional): during some training regimes (e.g., masked language modelling on the decoder side) you may also want to hide a specific future token while still allowing later tokens to attend to earlier ones.

Think of the mask as a binary matrix that multiplies the raw attention scores before the softmax. A zero entry blocks the connection; a one lets the score pass through. After masking, the softmax normalises over the *allowed* positions only.

## How it works  

1. **Compute raw attention scores**  
   For queries **Q**, keys **K**, and values **V** (all shape *T × d*), the scaled dot‑product scores are  

   `scores = (Q @ K.T) / sqrt(d)`  

2. **Build the mask matrix**  
   *Causal mask*: a lower‑triangular matrix `C` where `C[i, j] = 1` if `j ≤ i` else `0`.  
   *Padding mask*: a column vector `p` of length *T* where `p[i] = 0` if position *i* is padding, else `1`. Broadcast to a *T × T* matrix `P = p[:, None]`.  
   *Combined mask*: `M = C * P` (element‑wise). For optional future‑token masking, create a matrix `F` with zeros at the positions you want to hide and multiply: `M = M * F`.  

3. **Apply mask to scores**  
   Replace masked positions with a large negative constant (e.g., `-1e9`) so that after softmax they become effectively zero:  

   `masked_scores = scores.masked_fill(M == 0, -1e9)`  

4. **Softmax over allowed positions**  

   `attn_weights = softmax(masked_scores, dim=-1)`  

5. **Weighted sum**  

   `output = attn_weights @ V`  

The key formula for the final attention output is therefore  

`output_i = sum_{j ≤ i, not padded} softmax((Q_i·K_j)/sqrt(d)) * V_j`  

All modern libraries implement this efficiently using batched operations; the mask is usually passed as a boolean tensor to `torch.nn.functional.scaled_dot_product_attention` or similar.

## Worked example  

Suppose a batch contains two target sequences, each padded to length 5:

| batch | token index | token id | padding? |
|------|-------------|----------|----------|
| 0    | 0           | 12       | no       |
| 0    | 1           | 7        | no       |
| 0    | 2           | 3        | no       |
| 0    | 3           | <pad>    | yes      |
| 0    | 4           | <pad>    | yes      |
| 1    | 0           | 5        | no       |
| 1    | 1           | 9        | no       |
| 1    | 2           | <pad>    | yes      |
| 1    | 3           | <pad>    | yes      |
| 1    | 4           | <pad>    | yes      |

```python
import torch
import torch.nn.functional as F

# dummy Q, K, V (batch, seq_len, dim)
batch, T, d = 2, 5, 4
Q = torch.randn(batch, T, d)
K = torch.randn(batch, T, d)
V = torch.randn(batch, T, d)

# 1. raw scores
scores = torch.matmul(Q, K.transpose(-2, -1)) / d**0.5   # (2,5,5)

# 2. causal mask
causal = torch.tril(torch.ones(T, T)).bool()            # (5,5)

# 3. padding mask
pad_mask = torch.tensor([[1,1,1,0,0],
                         [1,1,0,0,0]], dtype=torch.bool)   # (2,5)
pad_mask = pad_mask.unsqueeze(1)                       # (2,1,5) broadcast

# 4. combine
mask = causal & pad_mask                                 # (2,5,5)

# 5. apply mask
scores = scores.masked_fill(~mask, -1e9)

# 6. softmax
attn = F.softmax(scores, dim=-1)

# 7. output
out = torch.matmul(attn, V)      # (2,5,4)
print(out.shape)
```

The resulting `out` respects causality (no attention to future indices) and ignores padded positions (rows 3‑4 for batch 0 and rows 2‑4 for batch 1 contain only zeros after softmax).

## When to use it and trade‑offs  

| Situation                              | Mask type needed | Impact on compute | Typical pitfalls |
|----------------------------------------|------------------|-------------------|------------------|
| Standard autoregressive generation     | causal + padding| negligible (binary ops) | forgetting to broadcast padding mask |
| Teacher‑forcing training with variable lengths | causal + padding| same as above | using a single mask for all batches leads to leakage |
| Masked language modelling on decoder side | causal + padding + future‑token | extra mask multiplication | over‑masking can reduce gradient flow |
| Memory‑constrained inference (e.g., streaming) | causal only (no padding) | smaller mask, lower memory | must handle variable‑length streams manually |

Causal masks are mandatory for any decoder that will be used for generation. Padding masks are required only when batches contain sequences of different lengths. Adding a future‑token mask is optional and useful for specialised pre‑training objectives.

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using an upper‑triangular mask (allowing future tokens) | Model sees information it should not have; evaluation metrics become unrealistically high | Use `torch.tril` or `np.tril` |
| Applying the same mask to all batch elements regardless of padding | Padded positions contribute non‑zero attention, corrupting gradients | Build a per‑example padding vector and broadcast |
| Forgetting to set the masked value to a large negative number | Softmax turns `0` into a non‑zero probability, leaking information | Use `-1e9` or `-inf` via `masked_fill` |
| Mixing boolean and float masks without casting | Element‑wise multiplication may cast to `int`, causing type errors | Convert masks to the same dtype as scores (`float`) before multiplication |
| Re‑computing the causal mask inside the training loop | Unnecessary overhead, especially for long sequences | Pre‑compute once per maximum length and reuse |

## How interviewers test this  

* **Direct question**: “Explain how a transformer decoder prevents attending to future tokens.”  
  *Strong answer*: Define causal mask, show lower‑triangular matrix, mention masking before softmax, and note why it’s required for autoregressive generation.  
* **Coding prompt**: “Write a PyTorch function that takes a batch of target lengths and returns the combined causal‑padding mask.”  
  *Key points*: Use `torch.arange`, compare with lengths, `torch.tril`, and broadcasting.  
* **Design scenario**: “You need to fine‑tune a decoder on a dataset with many short sentences padded to length 128. What masking strategy would you adopt and why?”  
  *Good answer*: Explain per‑example padding mask, combine with causal mask, discuss memory impact, and optionally mention gradient checkpointing for long sequences.  
* **Follow‑up**: “If you wanted to train a decoder with a future‑token masking objective, how would you modify the mask?” – Expect mention of an additional binary matrix that zeros out the specific future position.

Interviewers often probe understanding of the *why* (preventing information leakage) and the *how* (binary matrix, large‑negative fill, softmax). Demonstrating a short, correct code snippet is a strong signal.

## Frequently asked questions  

### How does the mask interact with multi‑head attention?  
Each head receives the same mask because the mask operates on the score matrix before the softmax. The mask is broadcast across the head dimension, so all heads attend to the same allowed positions.

### Can I use a float mask with values in \[0,1\] instead of binary?  
Yes, but the values are interpreted as additive bias before softmax. Using `0` and `-inf` (or a large negative constant) is standard because it guarantees zero probability for masked entries.

### Do I need a separate mask for the encoder‑decoder attention?  
No. Encoder‑decoder attention attends over the encoder output, which is already fully visible. Only the decoder self‑attention requires causal masking; padding masks are still applied to the encoder output if it contains pads.

### What is the effect of masking on gradient flow?  
Masked positions receive a softmax output of zero, so their gradients are also zero. This prevents gradients from propagating through padded or future tokens, keeping updates focused on valid context.

### How does masking affect inference speed?  
During generation, the mask is triangular and can be implemented as a causal convolution or by incremental caching, eliminating the need to materialise the full mask matrix. This reduces both memory and compute overhead.  

---  

Understanding and implementing decoder attention masks is a core skill for any senior ML engineer working with transformers. Mastery of the underlying mathematics, efficient PyTorch code, and the ability to reason about edge cases will set you apart in technical interviews.
