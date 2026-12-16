---
title: Cosine similarity loss for metric learning
description: Learn how cosine similarity loss trains embeddings, its formulation, practical example, interview relevance, and related concepts in metric learning.
track: deep-learning
updated: 2026-12-10
review: flagged
---
Cosine similarity loss measures the angular distance between embedding vectors, encouraging same‑class pairs to align and different‑class pairs to diverge. It is often used in metric learning tasks such as face recognition or retrieval.  

## Explanation  
Cosine similarity between two vectors \(x\) and \(y\) is defined as  
cos_sim(x,y) = (x·y) / (||x||·||y||).  
The loss for a pair with label \(y_{ij}\in\{+1,-1\}\) is  
L = 0.5 * (1 - y_{ij} * cos_sim(x_i,x_j)).  
Positive pairs minimise the angle (cos_sim → 1), negative pairs maximise it (cos_sim → –1).  

Unlike Euclidean losses, cosine loss is scale‑invariant; only direction matters. This reduces sensitivity to magnitude variations caused by batch normalisation or varying feature norms, leading to more stable training and better generalisation in high‑dimensional embedding spaces.  

## Example  
```python
import torch
import torch.nn.functional as F

x1 = torch.tensor([1., 0., 0.])
x2 = torch.tensor([0., 1., 0.])
x3 = torch.tensor([0.9, 0.1, 0.])

def cos_loss(a, b, pos=True):
    cos = F.cosine_similarity(a, b, dim=0)
    return 0.5 * (1 - (1 if pos else -1) * cos)

loss_pos = cos_loss(x1, x3, pos=True)   # ~0.05
loss_neg = cos_loss(x1, x2, pos=False)  # ~1.0
```
The positive pair (x1, x3) has a small loss because the vectors are almost aligned, whereas the negative pair (x1, x2) incurs a large loss.  

## Why it matters in interviews  
Interviewers often ask about loss functions for embedding learning. Demonstrating knowledge of cosine loss shows awareness of scale invariance and its practical benefits over Euclidean losses. It also hints at understanding of contrastive learning variants such as NT‑Xent or InfoNCE, which build on cosine similarity.  

## Related terms  
- **Euclidean distance loss** – penalises magnitude differences, sensitive to scale.  
- **Contrastive loss** – general framework that can use cosine or Euclidean similarity.  
- **Triplet loss** – optimises relative distances using anchor‑positive‑negative triples.  
- **InfoNCE** – contrastive loss with softmax over many negatives, often uses cosine similarity.  
- **Metric learning** – broader field of learning distance functions for similarity search.  

## Frequently asked questions  
### What is the advantage of cosine loss over Euclidean loss?  
Cosine loss is scale‑invariant, so embeddings are compared by direction only. This reduces the impact of varying norms caused by regularisation or batch normalisation, leading to more robust similarity learning.  

### How does cosine loss handle class imbalance?  
Because it focuses on pairwise angles, it is less affected by class imbalance than margin‑based losses. However, careful sampling of positive/negative pairs is still required to avoid bias.  

### Can cosine loss be combined with other regularisers?  
Yes, weight decay or L2 regularisation can be applied to the embedding weights, and batch normalisation can be used before the final projection layer. These techniques complement cosine loss by controlling magnitude while the loss itself ignores it.
