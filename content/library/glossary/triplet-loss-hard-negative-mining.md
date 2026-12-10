---
title: Triplet loss and hard negative mining
description: Learn the triplet loss formula, hard negative mining strategy, a PyTorch example, and why it matters for ML interview questions
track: deep-learning
updated: 2026-12-10
review: passed
---
Triplet loss measures how well an embedding model separates an anchor from a positive example while pushing it away from a negative example. It is commonly used in face verification, product search, and metric learning tasks.  

## Explanation  
The loss for a single triplet (a, p, n) is  
`L = max(0, ||f(a)-f(p)||^2 - ||f(a)-f(n)||^2 + margin)`  
where `f(.)` is the embedding function, and `margin` enforces a minimum distance between positive and negative pairs. The loss is zero when the negative is farther than the positive by at least `margin`.  

Hard negative mining selects negatives that violate the margin the most, i.e. those with `||f(a)-f(n)||^2 < ||f(a)-f(p)||^2 + margin`. By focusing on these “hard” negatives, the model learns more discriminative features and converges faster.  

## Example  
```python
import torch
from torch.nn.functional import normalize

# dummy embeddings
a = torch.tensor([0.5, 0.1])
p = torch.tensor([0.6, 0.0])
n = torch.tensor([0.2, 0.4])

margin = 0.2
ap = torch.norm(a-p)**2
an = torch.norm(a-n)**2
loss = torch.clamp(ap - an + margin, min=0)
print(loss)  # 0.04 because negative is already far enough
```
If `n` were `[0.55, 0.15]`, `loss` would be positive, indicating a hard negative.  

## Why it matters in interviews  
Interviewers often ask about metric learning, face recognition pipelines, or how to train embeddings efficiently. Understanding triplet loss and hard negative mining shows you can design loss functions that enforce relative distances and optimise training data selection.  

## Related terms  
- **Contrastive loss** – pulls pairs together or pushes them apart with a single margin.  
- **InfoNCE** – a contrastive loss that uses a softmax over many negatives.  
- **Cosine similarity** – often used instead of Euclidean distance in embeddings.  
- **Batch hard mining** – selects hardest positives/negatives within a mini‑batch.  
- **Semi‑hard mining** – picks negatives that are farther than positives but still within the margin.  

## Frequently asked questions  
### What is the difference between hard and semi‑hard mining?  
Hard mining picks negatives that violate the margin, while semi‑hard picks negatives that are farther than positives but still within the margin. Semi‑hard negatives can provide stable gradients when hard negatives are scarce.  

### Can triplet loss be used with classification tasks?  
Triplet loss is primarily for metric learning; it can be combined with a classification head (e.g., softmax) in multi‑task setups, but it is not a substitute for cross‑entropy in standard classification.  

### How many negatives should I use per anchor?  
A common strategy is to use all negatives in a batch (batch‑hard) or a fixed number of hard negatives per anchor. The exact number depends on GPU memory and the dataset size; typical values range from 4 to 32.
