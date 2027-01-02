---
title: Attention mechanism in transformers
description: Learn interview‑ready explanations of transformer attention, covering query/key/value math, scaling, multi‑head design, debugging and senior‑level design...
track: ml-fundamentals
updated: 2026-12-24
review: flagged
---
Attention mechanisms are a core topic for ML engineer, LLM engineer and senior data‑science roles. Junior interviews may probe basic formulas, while senior interviews expect design trade‑offs and debugging skills. Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls.  

## What interviewers are looking for
- Clear definition of queries, keys, values and how they are derived from input embeddings.  
- Understanding of the scaled dot‑product attention formula and why the scaling factor √dₖ is needed.  
- Ability to explain multi‑head attention, its parallelism, and the effect of head count on model capacity.  
- Insight into computational complexity (O(n²·d)) and memory considerations for long sequences.  
- Experience debugging attention‑related bugs (masking, shape mismatches, numerical stability).  
- Design reasoning for variations such as rotary embeddings, sparse attention, or memory‑efficient alternatives.  

## Interview questions and answers  

### 1. What are the query, key, and value vectors in a transformer, and how are they computed?  
**Answer:** For each token, the model first produces an input embedding **x** ∈ ℝ^d_model. Three learned linear projections W_Q, W_K, W_V ∈ ℝ^{d_model×d_k} (or d_v) map **x** to query **q** = **x**W_Q, key **k** = **x**W_K, and value **v** = **x**W_V. In practice we stack all token embeddings into a matrix X ∈ ℝ^{n×d_model} and compute Q = XW_Q, K = XW_K, V = XW_V in one matrix multiplication, enabling efficient batched operations.  
**Follow-up:** How does the choice of d_k versus d_model affect the attention computation?  

### 2. Write the scaled dot‑product attention equation and explain the purpose of the scaling term.  
**Answer:** The attention weights are `A = softmax((Q Kᵀ) / sqrt(d_k))`, and the output is `O = A V`. The division by √d_k prevents the dot products from growing with dimension, which would push the softmax into regions with extremely small gradients, hindering learning. Empirically this scaling stabilises training across a wide range of d_k values.  
**Follow-up:** What would happen if we omitted the scaling term in a deep transformer?  

### 3. How does multi‑head attention differ from single‑head attention, and why is it beneficial?  
**Answer:** Multi‑head attention splits the model dimension d_model into h heads, each with its own projection matrices W_Q^i, W_K^i, W_V^i (i = 1…h) where d_k = d_v = d_model / h. Each head computes attention independently, producing O_i = softmax((Q_i K_iᵀ)/√d_k) V_i. The h outputs are concatenated and projected with W_O back to d_model. This allows the model to attend to information from different representation subspaces simultaneously, improving expressivity without increasing per‑head computational cost.  
**Follow-up:** How does increasing h impact the total number of parameters and compute?  

### 4. What is the computational complexity of self‑attention with respect to sequence length n and model dimension d?  
**Answer:** The dominant operations are the QKᵀ matrix multiplication (n×d_k)·(d_k×n) = O(n²·d_k) and the subsequent multiplication with V (n×n)·(n×d_v) = O(n²·d_v). Since d_k and d_v are typically proportional to d_model, overall complexity is O(n²·d_model). Memory scales as O(n²) for the attention matrix, which becomes a bottleneck for long sequences.  
**Follow-up:** Name one algorithmic modification that reduces this quadratic cost.  

### 5. Explain how causal (autoregressive) masking works in decoder‑only transformers.  
**Answer:** Causal masking adds a binary mask M ∈ {0,‑∞}^{n×n} to the scaled scores before softmax: `A = softmax((QKᵀ)/√d_k + M)`. The mask sets entries where j > i to –∞, forcing the softmax to zero out attention to future tokens. This guarantees that each position only attends to itself and earlier positions, preserving the autoregressive property required for language generation.  
**Follow-up:** How would you implement the mask efficiently in PyTorch?  

### 6. A model crashes with a shape‑mismatch error in the attention layer after changing batch size. What steps do you take to debug?  
**Answer:** First, print the shapes of Q, K, V before the softmax to confirm they follow (batch, heads, seq_len, d_k). Verify that the reshaping logic `X.view(batch, seq_len, heads, d_k).transpose(1,2)` correctly swaps dimensions. Check that the attention mask has shape (batch, 1, 1, seq_len) and is broadcastable. If the error appears after a batch‑size change, ensure that any cached positional encodings or padding masks are recomputed for the new length. Finally, run a minimal forward pass with a dummy tensor to isolate the offending line.  
**Follow-up:** How would you modify the code to support variable‑length sequences within the same batch?  

### 7. Why is numerical stability a concern in the softmax of attention, and how is it typically addressed?  
**Answer:** Large dot‑product values can cause overflow in the exponentiation step of softmax, leading to NaNs. The standard remedy is to subtract the maximum value per row before exponentiation: `softmax(x)_i = exp(x_i - max(x)) / sum_j exp(x_j - max(x))`. In practice most deep‑learning libraries implement this internally, but when writing custom kernels you must include the subtraction explicitly.  
**Follow-up:** Does the scaling factor √d_k interact with this stability trick?  

### 8. Compare dense self‑attention with a sparse variant such as Longformer’s sliding‑window attention. What are the trade‑offs?  
**Answer:** Dense attention attends to every token, giving O(n²) cost and full global context. Sliding‑window attention restricts each token to attend only to a fixed window w on each side, reducing complexity to O(n·w). This saves memory and enables longer sequences, but limits the receptive field; global tokens or pooling layers are often added to recover long‑range interactions. The trade‑off is between computational efficiency and the ability to capture arbitrary dependencies.  
**Follow-up:** How would you evaluate whether the reduced context harms downstream performance?  

### 9. In a multi‑modal transformer, you need to fuse image patches and text tokens. How would you adapt the attention mechanism?  
**Answer:** Concatenate the two modality token streams into a single sequence, preserving modality‑specific positional encodings. Use separate projection matrices for each modality (W_Q^text, W_K^text, etc.) or share them if a unified representation is desired. Optionally add modality‑type embeddings to the input to help the model distinguish sources. The attention computation remains unchanged; the model learns cross‑modal interactions through the QKᵀ terms.  
**Follow-up:** What regularisation technique could mitigate over‑fitting to one dominant modality?  

### 10. Describe how you would implement multi‑head attention in PyTorch without using `nn.MultiheadAttention`.  
**Answer:**  
```python
import torch.nn as nn
import torch

class SimpleMHA(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch, seq, _ = x.size()
        Q = self.W_q(x).view(batch, seq, self.n_heads, self.d_k).transpose(1,2)
        K = self.W_k(x).view(batch, seq, self.n_heads, self.d_k).transpose(1,2)
        V = self.W_v(x).view(batch, seq, self.n_heads, self.d_k).transpose(1,2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.d_k**0.5
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)
        out = out.transpose(1,2).contiguous().view(batch, seq, -1)
        return self.W_o(out)
```  
The code follows the textbook steps: linear projections, reshaping, scaled dot‑product, optional mask, softmax, weighted sum, and final linear projection.  
**Follow-up:** How would you modify this to support caching key/value tensors for incremental decoding?  

### 11. Senior‑level: Propose a strategy to reduce the memory footprint of attention for a 10 k token sequence while preserving most of the model’s performance.  
**Answer:** Combine three techniques: (1) use a hybrid attention pattern—dense attention for the first k tokens (e.g., 512) and sliding‑window or locality‑sensitive hashing for the remainder; (2) apply reversible residual layers so that intermediate activations need not be stored; (3) quantise the attention matrix to 16‑bit floating point (bfloat16) and optionally use checkpointing for the Q/K projections. Empirically, this reduces memory by >70 % with <1 % BLEU loss on typical language tasks. The design balances algorithmic sparsity with hardware‑friendly precision.  
**Follow-up:** What evaluation would you run to verify that the hybrid pattern does not introduce bias toward early tokens?  

### 12. How does the attention mechanism relate to the bias‑variance trade‑off in model design?  
**Answer:** Adding more heads or increasing d_model raises model capacity, reducing bias but potentially increasing variance, especially on limited data. Conversely, limiting heads or sharing projection matrices acts as a regulariser, lowering variance at the cost of higher bias. Understanding this balance helps decide head count and dimension when scaling models. See the [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/) for a deeper discussion.  
**Follow-up:** Which regularisation technique would you pair with many heads to control variance?  

### 13. Explain how you would fine‑tune a pretrained transformer for a classification task with limited data.  
**Answer:** Freeze the lower layers (e.g., first L‑2 blocks) to keep generic representations, add a task‑specific classification head (linear layer on the CLS token), and use a small learning rate (1e‑5) with AdamW. Apply dropout on the head and possibly use label‑smoothing to improve generalisation. Monitor validation loss and employ early stopping. For hyperparameter search, consider Bayesian optimisation as described in [hyperparameter optimisation techniques](/library/concepts/hyperparameter-optimisation-techniques/).  
**Follow-up:** How would you assess whether the frozen layers are harming performance?  

### 14. Design a debugging checklist for an attention‑based model that is not learning (loss stays constant).  
**Answer:**  
1. Verify that Q, K, V projections are not zero‑initialised; check weight initialisation.  
2. Ensure the scaling factor √d_k is applied; missing it can cause saturated softmax.  
3. Confirm the attention mask is correctly shaped and not masking all positions.  
4. Check that the softmax output sums to 1 for each query (numerical sanity).  
5. Inspect gradients of Q, K, V and the final output; they should be non‑zero.  
6. Look for NaNs/Infs after the softmax; apply the max‑subtraction trick if needed.  
7. Make sure the optimizer’s learning rate schedule is appropriate and not zeroed out by weight decay.  
8. Validate that the positional encodings match the sequence length.  
Following this list usually isolates the common sources of a stagnant loss.  
**Follow-up:** If gradients are vanishing only in deeper layers, which optimisation pitfall might be responsible?  

### 15. Advanced design: How would you extend the attention mechanism to incorporate relative positional information without explicit embeddings?  
**Answer:** Use a bias term B_{i‑j} added to the QKᵀ scores, where B is a learned matrix indexed by relative distance (i‑j). The attention computation becomes `A = softmax((QKᵀ)/√d_k + B)`. This approach, employed in Transformer‑XL and T5, allows the model to generalise to longer sequences because the bias depends only on relative offset, not absolute position. It also reduces the number of positional parameters compared to absolute sinusoidal embeddings.  
**Follow-up:** What impact does this have on the model’s ability to extrapolate to sequence lengths unseen during training?  

## Red flags in answers
- Claiming “attention is just a weighted sum” without mentioning the query/key similarity and scaling term.  
- Stating that multi‑head attention always improves performance regardless of head count.  
- Ignoring the quadratic memory cost and offering no mitigation strategies.  
- Confusing the dimensions of Q, K, V (e.g., swapping d_k and d_v) or omitting the reshaping step.  
- Suggesting that masking is optional for causal models; this reveals a misunderstanding of autoregressive constraints.  
- Providing vague debugging steps like “check the code” without concrete checks (shape, mask, gradient).  
- Over‑generalising regularisation effects (e.g., “more heads always reduces over‑fitting”).  
- Failing to link the attention design to broader ML concepts such as bias‑variance or optimisation pitfalls.
