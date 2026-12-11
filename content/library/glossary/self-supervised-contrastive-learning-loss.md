---
title: Self‑supervised contrastive learning loss
description: Learn the InfoNCE contrastive loss, its temperature role, and a minimal PyTorch implementation for self‑supervised learning.
track: deep-learning
updated: 2026-12-11
review: passed
---
InfoNCE is a contrastive objective that pulls representations of positive pairs together while pushing negatives apart, normalised by a temperature parameter. It is the core loss in SimCLR, MoCo, and many other self‑supervised frameworks.  

## Explanation  
InfoNCE operates on a batch of embeddings \(z_i\) and their positives \(z_j\). For each anchor \(i\), the loss is  

```
L_i = -log( exp(sim(z_i, z_j)/τ) / Σ_{k≠i} exp(sim(z_i, z_k)/τ) )
```

where `sim` is cosine similarity, `τ` is temperature, and the denominator sums over all other samples in the batch (including the positive pair). A lower τ sharpens the softmax, making the model focus more on the hardest negatives.  

The temperature controls the entropy of the distribution:  
- τ → 0: loss becomes a hard contrastive loss, emphasising the nearest negative.  
- τ → ∞: loss becomes uniform, reducing discriminative power.  

## Example  
```python
import torch
import torch.nn.functional as F

def info_nce_loss(z, temperature=0.07):
    # Normalise embeddings to unit length
    z = F.normalize(z, dim=1)
    batch_size = z.size(0)
    # SimCLR-style positives: each sample has its positive at index i+N (or i-N)
    assert batch_size % 2 == 0, "Batch size must be even for SimCLR-style positives"
    similarity = torch.mm(z, z.t())          # [B, B]
    # Create mask for positive pairs
    half = batch_size // 2
    positive_mask = torch.zeros_like(similarity, dtype=torch.bool, device=z.device)
    positive_mask[:half, half:] = True
    positive_mask[half:, :half] = True
    # Mask for self (diagonal)
    mask = torch.eye(batch_size, dtype=torch.bool, device=z.device)
    # Negatives are all other samples except anchor and positive
    negative_mask = ~mask & ~positive_mask
    positives = similarity[positive_mask].view(batch_size, 1)
    negatives = similarity[negative_mask].view(batch_size, -1)
    logits = torch.cat([positives, negatives], dim=1)
    logits /= temperature
    labels = torch.zeros(batch_size, dtype=torch.long, device=z.device)
    return F.cross_entropy(logits, labels)

# Dummy data
z = torch.randn(4, 128)
loss = info_nce_loss(z)
print(loss)
```

The function normalises embeddings, builds a similarity matrix, and applies the InfoNCE formula with the correct positive/negative masking.  

## Why it matters in interviews  
Candidates should explain how InfoNCE differs from contrastive losses like NT‑Xent, the role of temperature, and why a large batch or memory queue is often used. Understanding the trade‑off between positive and negative sampling is key for designing scalable self‑supervised pipelines.  

## Related terms  
- **Contrastive loss variants (NT‑Xent, InfoNCE)** – different formulations of the softmax denominator.  
- **Self‑supervised vision pretraining: SimCLR vs MoCo** – contrasting batch‑based vs queue‑based negatives.  
- **Batch normalisation: why it works and when to use it** – often paired with contrastive training to stabilise embeddings.  
- **Adam optimiser hyperparameters and their impact** – learning rate and β values affect convergence of InfoNCE.  
- **Gradient clipping techniques for RNNs** – useful when contrastive loss is applied to recurrent encoders.  

## Frequently asked questions  
### What happens if I set τ too high?  
A high temperature flattens the softmax, making positives and negatives indistinguishable. The model learns weaker embeddings and training stalls.  

### Can I use a different similarity metric?  
Yes. While cosine is common, dot product or Euclidean distance can be used, but the temperature must be tuned accordingly.  

### Why do we normalise embeddings before computing InfoNCE?  
Normalisation ensures that the similarity range is bounded, stabilising the softmax and preventing large norms from dominating the loss.
