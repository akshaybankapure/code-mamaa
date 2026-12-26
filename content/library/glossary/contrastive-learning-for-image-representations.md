---
title: Contrastive learning for image representations
description: Learn how InfoNCE drives contrastive learning, the role of data augmentation, and how to evaluate image representations for interview readiness.
track: llm-genai
updated: 2026-12-16
review: passed
---
Contrastive learning trains a neural encoder to bring representations of similar views of the same image close together while pushing apart representations of different images.  
The core objective is the InfoNCE loss:  

`InfoNCE = -log( exp(sim(z_i, z_j)/τ) / sum_{k=1}^{2N, k≠i} exp(sim(z_i, z_k)/τ) )`  

where `z_i` and `z_j` are embeddings of two augmentations of the same image, `sim` is cosine similarity, and the denominator sums over all positives and negatives in the batch (excluding the anchor itself).  

## Explanation  
InfoNCE is a lower‑bound on mutual information between the encoder output and the input image. By sampling many negative pairs from the same batch, the model learns a discriminative embedding space without labels. Contrastive data‑augmentation—random crops, colour jitter, Gaussian blur—creates positive pairs that preserve semantic content while varying low‑level details.  

The loss encourages the dot product of a positive pair to be high relative to all other pairs. In practice, a temperature hyperparameter `τ` scales similarities: `sim(z_i, z_j)/τ`. A smaller `τ` sharpens the distribution, making the model focus on harder negatives.  

## Example  
```python
import torch, torch.nn.functional as F
z_i, z_j = torch.randn(4, 128), torch.randn(4, 128)  # batch of 4 pairs
z = torch.cat([z_i, z_j], dim=0)                     # 8 embeddings
sim = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2)
mask = torch.eye(8, dtype=torch.bool)
logits = sim / 0.07
logits[mask] = float('-inf')
# Each anchor's positive is the other view in the pair
labels = torch.arange(8).reshape(4, 2).transpose(0, 1).reshape(-1)  # [1,0,3,2,5,4,7,6]
loss = F.cross_entropy(logits, labels)
print(loss.item())
```
With a batch of 4 images, the loss pulls the two views of each image together while separating all others.  

## Why it matters in interviews  
Interviewers often ask how self‑supervised vision models learn useful features without labels. Understanding InfoNCE, augmentation strategies, and evaluation metrics (e.g. linear probe accuracy, k‑NN classification) demonstrates depth in representation learning. It also shows familiarity with recent benchmarks like ImageNet‑1K self‑supervised protocols.  

## Related terms  
- **Contrastive loss** – general family of losses that compare pairs, of which InfoNCE is a specific instance.  
- **Linear probe** – training a simple classifier on frozen embeddings to gauge representation quality.  
- **Momentum encoder** – a slowly updated copy of the encoder used to generate stable negative samples.  
- **Hard negative mining** – selecting negatives that are close to positives to improve training.  
- **Self‑supervised learning** – training signals derived from the data itself, such as contrastive pairs.  

### Frequently asked questions  
#### What is the role of temperature in InfoNCE?  
Temperature `τ` controls the softness of the similarity distribution. A low `τ` makes the model focus on distinguishing hard negatives; a high `τ` smooths the distribution, potentially easing optimisation but reducing discriminative power.  

#### How does contrastive learning differ from supervised classification?  
Contrastive learning does not use class labels; it relies on data augmentations to create positives and uses all other samples as negatives. The objective maximises mutual information rather than cross‑entropy with a target class.  

#### Can InfoNCE be used with very large batch sizes?  
Yes, larger batches provide more negatives, tightening the InfoNCE bound. Practical implementations often use memory banks or momentum encoders to approximate large‑batch behaviour when GPU memory is limited.
