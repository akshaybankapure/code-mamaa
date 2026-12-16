---
title: LLM model compression via pruning
description: Learn how structured and unstructured pruning compress LLMs, the role of fine‑tuning, trade‑offs, and interview questions around model size, speed, and...
track: llm-genai
updated: 2026-12-12
review: passed
---
LLM model compression via pruning reduces the number of parameters in a transformer without retraining from scratch. It removes weights or entire sub‑structures that contribute little to the model’s predictive power, then optionally fine‑tunes the remaining weights to recover performance.  

## Explanation  
Pruning can be **unstructured** (individual weights set to zero) or **structured** (removing entire neurons, attention heads, or layers). Unstructured pruning yields a sparse weight matrix; structured pruning keeps the model shape dense but smaller, enabling better hardware utilisation. The pruning mask `m` is applied as `W' = m ⊙ W`, where `⊙` is element‑wise multiplication.  

After pruning, a brief fine‑tuning phase (often a few epochs with a reduced learning rate) restores accuracy. The trade‑off is between compression ratio, latency, and loss in perplexity. Structured pruning typically incurs less inference overhead than unstructured pruning, which may require sparse matrix support.  

## Example  
```python
import torch
import torch.nn as nn

# Simple transformer block
class Block(nn.Module):
    def __init__(self, dim=64, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads)
        self.ff = nn.Sequential(nn.Linear(dim, dim*4), nn.ReLU(), nn.Linear(dim*4, dim))

    def forward(self, x):
        x, _ = self.attn(x, x, x)
        return self.ff(x)

model = Block()
# Structured pruning: remove head 2
mask = torch.ones_like(model.attn.in_proj_weight)
mask[:, 2*64:3*64] = 0  # zero out head 2 weights
model.attn.in_proj_weight.data.mul_(mask)

# Fine‑tune for 2 epochs
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
for _ in range(2):
    loss = model(torch.randn(10, 1, 64)).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```
The model now has about 66.7 % of the original attention parameters and a small accuracy drop after fine‑tuning.  

## Why it matters in interviews  
Interviewers assess understanding of how pruning balances size, speed, and quality. They probe the candidate’s ability to choose between structured and unstructured pruning, to design a fine‑tuning schedule, and to evaluate trade‑offs using metrics like perplexity or latency. Demonstrating knowledge of pruning masks, sparsity patterns, and hardware implications signals readiness for production‑level LLM optimisation.  

## Related terms  
- **Quantisation** – reducing weight precision to 8‑bit or lower.  
- **Knowledge distillation** – training a smaller student from a larger teacher.  
- **Parameter‑efficient fine‑tuning** – freezing most weights and training a small adapter.  
- **Sparse attention** – limiting attention to a subset of tokens.  
- **Model scaling laws** – predicting performance as a function of size.  

## Frequently asked questions  
### What is the difference between structured and unstructured pruning?  
Structured pruning removes whole units (heads, layers), keeping a dense shape that is hardware friendly. Unstructured pruning zeroes individual weights, leading to sparse matrices that need specialised kernels for speed.  

### Why is fine‑tuning necessary after pruning?  
Pruning perturbs the model’s internal representations. Fine‑tuning readjusts the remaining weights to recover lost accuracy, often with a lower learning rate and fewer epochs than full training.  

### How do you measure the impact of pruning on LLM performance?  
Common metrics include perplexity on a validation set, inference latency, and throughput. Comparing these before and after pruning quantifies the trade‑off between compression and quality.
