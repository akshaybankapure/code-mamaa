---
title: Self‑supervised vision pretraining: SimCLR vs MoCo
description: Learn the key differences between SimCLR and MoCo self‑supervised vision pretraining, focusing on momentum encoders, queue size, and negative sampling...
track: deep-learning
updated: 2026-12-13
review: flagged
---
Self‑supervised vision pretraining learns image representations without labels by pulling together augmented views of the same image and pushing apart different images. SimCLR and MoCo are two seminal contrastive frameworks; understanding their design choices is essential for building scalable, high‑quality visual encoders.

## Intuition  

Both methods create a *positive pair* from two random augmentations of the same image and treat all other images in the current batch (or a memory bank) as *negatives*. The core intuition is that a good encoder should map semantically similar views to nearby points in representation space while spreading unrelated images apart.  

SimCLR achieves this by computing all pairwise similarities inside a single mini‑batch. MoCo, by contrast, decouples the encoder that produces query embeddings from a *momentum encoder* that generates a large, slowly‑updated dictionary of keys. The momentum encoder and the dictionary (implemented as a FIFO queue) enable many more negatives than fit in a batch, improving the quality of the contrastive signal without increasing GPU memory.

## How it works  

1. **Data augmentation** – For each image `x` draw two stochastic augmentations `t1(x)` and `t2(x)`. Typical transforms include random cropping, colour jitter, Gaussian blur, and horizontal flip. See [data augmentation pipelines for image classification](/library/concepts/data-augmentation-image-classification/).  

2. **Encoders**  
   * SimCLR: a single backbone `f(·)` (e.g., ResNet‑50) followed by a projection head `g(·)` that maps to a `d`‑dimensional space.  
   * MoCo: two backbones `f_q(·)` (query) and `f_k(·)` (key). `f_k` is an exponential moving average of `f_q`:  

   `θ_k ← m·θ_k + (1‑m)·θ_q`  

   where `m ∈ [0,1)` is the momentum coefficient (commonly 0.999).  

3. **Representation extraction**  
   * SimCLR: `z_i = g(f(t_i(x)))` for both views `i ∈ {1,2}`.  
   * MoCo: `q = g(f_q(t_q(x)))` for the query view, `k = g(f_k(t_k(x)))` for the key view.  

4. **Negative set**  
   * SimCLR: all other `2(N‑1)` embeddings in the same batch of size `N`.  
   * MoCo: a queue `Q` of size `K` (e.g., 65 536) that stores keys from previous batches. After each iteration the newest key is enqueued and the oldest is dequeued.  

5. **Contrastive loss** – Both use the InfoNCE (a.k.a. NT‑Xent) objective:  

   `ℓ = -log( exp(sim(q, k⁺)/τ) / (exp(sim(q, k⁺)/τ) + Σ_{k⁻∈N} exp(sim(q, k⁻)/τ)) )`  

   where `sim(a,b) = a·b / (||a||·||b||)` is cosine similarity, `τ` is a temperature hyper‑parameter, `k⁺` is the positive key, and `N` is the negative set (batch or queue).  

6. **Training loop** – For each mini‑batch:  
   * Compute queries and positives.  
   * Retrieve negatives from the batch (SimCLR) or from `Q` (MoCo).  
   * Evaluate the loss, back‑propagate through `f_q` (and `g`).  
   * Update `θ_q` with SGD/Adam.  
   * Update `θ_k` with the momentum rule and enqueue the new key.  

The momentum update stabilises the dictionary: keys change slowly, preventing the loss from collapsing due to rapidly moving negatives.

## Worked example  

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models, transforms

# Simple SimCLR block
class SimCLR(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.backbone = models.resnet50(pretrained=False)
        self.backbone.fc = nn.Identity()          # remove classification head
        self.proj = nn.Sequential(
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, dim)
        )
    def forward(self, x):
        h = self.backbone(x)          # representation
        z = self.proj(h)              # projection
        z = F.normalize(z, dim=1)     # l2‑norm for cosine similarity
        return z

# MoCo components
class MoCo(nn.Module):
    def __init__(self, dim=128, K=65536, m=0.999, T=0.07):
        super().__init__()
        self.K, self.m, self.T = K, m, T
        self.encoder_q = SimCLR(dim)
        self.encoder_k = SimCLR(dim)
        for param_q, param_k in zip(self.encoder_q.parameters(),
                                    self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)   # initialise
            param_k.requires_grad = False
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        for param_q, param_k in zip(self.encoder_q.parameters(),
                                    self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        self.queue[:, ptr:ptr+batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

    def forward(self, im_q, im_k):
        q = self.encoder_q(im_q)                     # queries: NxC
        with torch.no_grad():
            self._momentum_update()
            k = self.encoder_k(im_k)                 # keys: NxC
        # compute logits
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)   # Nx1
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])  # NxK
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T
        labels = torch.zeros(logits.shape[0], dtype=torch.long)  # positive is first
        loss = F.cross_entropy(logits, labels)
        self._dequeue_and_enqueue(k)
        return loss
```

In this snippet, `K=65536` gives a queue of 65 k negative keys, far larger than a typical batch of 256. The momentum coefficient `m=0.999` ensures the key encoder evolves slowly.

## When to use it and trade‑offs  

| Aspect                     | SimCLR                                 | MoCo                                   |
|----------------------------|----------------------------------------|----------------------------------------|
| Negative pool size         | Limited to `2(N‑1)` (batch)            | Up to `K` (queue, e.g., 65 k)          |
| Memory requirement         | `O(N·C)` activations per step           | `O(K·C)` for queue (stored as fp16)    |
| Implementation complexity | Simple (single encoder)                | Requires momentum update & queue logic |
| Convergence speed          | Needs large batch (≥4 k) or gradient accumulation | Works with modest batch (≈256)        |
| Suitability for distributed training | Requires synchronized batch across GPUs | Queue can be local; easier multi‑GPU scaling |
| Typical use case           | Research prototypes, small‑scale labs | Large‑scale pretraining (e.g., ImageNet) |

Choose SimCLR when you have enough GPU memory to hold very large batches or when you prefer a minimal codebase. Opt for MoCo when batch size is constrained, you need many negatives, or you plan to train on many GPUs without cross‑GPU batch synchronisation.

## Common mistakes  

* **Treating the momentum encoder as trainable** – `θ_k` must be updated only by the EMA rule; back‑prop through it destroys the slow‑changing dictionary.  
* **Enqueueing before normalising** – Keys must be L2‑normalised before insertion; otherwise similarity scores become biased.  
* **Queue under‑flow** – Starting training before the queue is sufficiently populated leads to many duplicate negatives and weak gradients. Warm‑up the queue for a few thousand steps.  
* **Using the same augmentations for query and key** – SimCLR relies on strong stochastic augmentations; MoCo benefits from a slightly weaker augmentation on the key side to stabilise the dictionary.  
* **Neglecting temperature tuning** – `τ` strongly influences the sharpness of the softmax; values around 0.07 work for ImageNet but may need adjustment for smaller datasets.  

## How interviewers test this  

* **Typical question** – “Explain the difference between SimCLR and MoCo in terms of negative sampling.”  
  *Strong answer* – Mention batch‑wise negatives vs. a momentum‑updated queue, the role of the momentum encoder, and why a larger negative set improves the InfoNCE bound.  
* **Follow‑up** – “What is the purpose of the momentum coefficient, and how would you choose it?” – Discuss stability vs. freshness trade‑off, typical values (0.99–0.999), and effect on representation drift.  
* **Implementation probe** – “Write pseudo‑code for the MoCo update step.” – Expect the enqueue/dequeue logic and EMA update.  
* **Design scenario** – “You have 8 GB GPU memory and need to pre‑train on 1 M images. Which framework would you pick and why?” – Look for discussion of batch size limits, queue memory, and possible mixed‑precision training ([mixed‑precision training fundamentals](/library/concepts/mixed-precision-training-fundamentals/)).  

Interviewers may also ask about related concepts such as contrastive loss variants ([contrastive loss variants](/library/concepts/contrastive-loss-variants/)) or how batch normalisation interacts with large batch contrastive learning ([batch normalization why it works](/library/concepts/batch-normalization-why-it-works/)).

## Frequently asked questions  

### How does the queue size affect representation quality?  
A larger queue provides more diverse negatives, tightening the InfoNCE bound and usually improving downstream performance. Diminishing returns appear after ~65 k keys for ImageNet‑scale data.

### Can SimCLR be made to work with small batches?  
Yes, by using gradient accumulation to simulate a large effective batch or by employing memory banks (e.g., MoCo‑style queue). However, training becomes slower and may need stronger regularisation.

### Why is the key encoder not trained with gradients?  
Because the key encoder must change slowly; otherwise the dictionary would become inconsistent between steps, causing the loss to collapse. The EMA provides a smooth trajectory.

### Is the projection head discarded after pretraining?  
Typically, yes. The projection head is used only for the contrastive objective; downstream tasks use the backbone’s output (often after a linear probe).  

### How important is the temperature hyper‑parameter?  
It scales the logits before the softmax. Low `τ` makes the distribution sharper, emphasizing hard negatives; high `τ` smooths it, reducing gradient variance. Empirically, values between 0.05 and 0.2 work well, but tuning is dataset‑dependent.
