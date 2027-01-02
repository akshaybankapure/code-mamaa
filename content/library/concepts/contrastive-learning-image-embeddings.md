---
title: Contrastive learning for image embeddings
description: Learn the InfoNCE objective, temperature tuning, augmentation pipelines, and interview‑ready insights on negative sampling in contrastive image embedding...
track: ml-coding
updated: 2026-12-23
review: passed
---
Contrastive learning trains image encoders to pull together different views of the same image while pushing apart views of different images. It enables high‑quality embeddings without class labels, powering downstream tasks such as retrieval, clustering, and few‑shot classification.

## Intuition  

Imagine a crowded room where each person holds a coloured card. You want to learn a representation that groups people with the same colour together while separating those with different colours. In contrastive learning the “cards” are two augmented views of the same image (positive pair) and all other images in the batch act as “different colours” (negatives). By repeatedly exposing the model to many such pairs, it learns to recognise invariant visual features—edges, textures, shapes—rather than superficial details.

The key insight is that the learning signal comes from *relative* similarity: an image only needs to be more similar to its own augmentations than to any other image in the current batch. This makes the objective robust to label noise and scalable to massive unlabeled datasets.

## How it works  

1. **Create a batch** of `N` raw images.  
2. **Apply stochastic augmentations** twice to each image, yielding `2N` views `{x_i, x_i'}`. Typical augmentations: random resized crop, colour jitter, Gaussian blur, horizontal flip.  
3. **Encode each view** with a backbone network `f(·)` (e.g., ResNet‑50) followed by a projection head `g(·)` that maps to a `d`‑dimensional space.  
   ```python
   z_i  = g(f(x_i))      # shape (d,)
   z_i' = g(f(x_i'))     # shape (d,)
   ```
4. **Normalize** the projections to unit length: `z = z / ||z||`.  
5. **Compute pairwise similarities** using the dot product (equivalent to cosine after normalisation). For a given anchor `z_i`, the similarity to a candidate `z_j` is `s_ij = z_i · z_j`.  
6. **Form the InfoNCE loss** for each anchor‑positive pair:  

   `ℓ_i = -log( exp(s_i,i' / τ) / Σ_{k=1}^{2N} 𝟙_{k≠i} exp(s_i,k / τ) )`  

   where `τ` is the temperature scaling factor controlling the sharpness of the softmax distribution. The denominator contains **all** other views in the batch, treating them as negatives.  
7. **Average** the loss over the `2N` anchors: `ℒ = (1 / 2N) Σ_i ℓ_i`.  
8. **Back‑propagate** through `f` and `g`. After training, discard the projection head and keep `f` as the image encoder.

### Temperature tuning  

- **Low τ (e.g., 0.05)** makes the softmax distribution peaked; the model focuses on the hardest negatives, which can accelerate convergence but risks gradient collapse if negatives are too similar.  
- **High τ (e.g., 0.5)** smooths the distribution, providing stable gradients at the cost of slower discrimination.  
- Empirically, τ in `[0.07, 0.2]` works well for ImageNet‑scale data. Tune by monitoring the *alignment* (average positive similarity) and *uniformity* (entropy of the embedding distribution) metrics; a balanced trade‑off often yields the best downstream performance.

### Data‑augmentation pipeline  

| Stage | Operation | Typical range / probability |
|-------|-----------|------------------------------|
| Geometric | RandomResizedCrop (scale 0.2‑1.0, ratio 0.75‑1.33) | always |
| Flip | HorizontalFlip | p=0.5 |
| Colour | ColorJitter (brightness 0.4, contrast 0.4, saturation 0.4, hue 0.1) | p=0.8 |
| Blur | GaussianBlur (kernel 23, sigma 0.1‑2.0) | p=0.5 |
| Grayscale | RandomGrayscale | p=0.2 |
| Cutout | RandomErasing (area 0.02‑0.2) | p=0.5 |

The pipeline must be stochastic; identical augmentations for the two views would collapse the loss to zero because the model could trivially copy the input.

## Worked example  

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models, transforms

# 1. backbone + projection head
backbone = models.resnet18(pretrained=False)
backbone.fc = nn.Identity()               # output 512‑dim features
proj_head = nn.Sequential(
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Linear(128, 64)
)

def encode(x):
    z = proj_head(backbone(x))
    return F.normalize(z, dim=1)           # unit‑norm

# 2. simple augmentation (two views)
aug = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
    transforms.ToTensor()
])

batch = torch.randn(4, 3, 224, 224)         # 4 raw images
x1 = torch.stack([aug(img) for img in batch])
x2 = torch.stack([aug(img) for img in batch])

z1, z2 = encode(x1), encode(x2)            # (4,64) each
z = torch.cat([z1, z2], dim=0)             # (8,64)

# 3. InfoNCE loss
def info_nce(z, tau=0.1):
    N = z.size(0) // 2                      # half‑batch size
    sim = torch.mm(z, z.t()) / tau          # (2N,2N) cosine similarity / τ
    mask = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -1e9)        # exclude self‑similarity
    # positives are i ↔ i+N (mod 2N)
    pos = (torch.arange(z.size(0), device=z.device) + N) % (2 * N)
    loss = -F.log_softmax(sim, dim=1)[torch.arange(z.size(0), device=z.device), pos].mean()
    return loss

loss = info_nce(z)
loss.backward()
print(f'loss = {loss.item():.4f}')
```

With a batch of 4 images the loss typically lands around `0.7` after a few hundred steps, indicating that positives are more similar than the average negative.

## When to use it and trade‑offs  

| Scenario | Benefits | Drawbacks |
|----------|----------|-----------|
| Unlabelled image collections (e.g., web‑scale) | No annotation cost; embeddings transfer well to many downstream tasks | Requires large batch sizes or memory‑efficient tricks (e.g., MoCo queue) to obtain enough negatives |
| Fine‑grained retrieval or clustering | Learns invariances to augmentations, improving semantic similarity | Sensitive to augmentation choice; overly aggressive transforms can hurt alignment |
| Limited compute (edge devices) | After pre‑training, inference is just a forward pass through `f` | Pre‑training may need multiple GPUs; temperature tuning adds a hyper‑parameter |
| Domain shift (medical, satellite) | Can be adapted with domain‑specific augmentations without labels | Negatives from the source domain may be too easy, reducing signal; may need hard‑negative mining |

## Common mistakes  

1. **Identical augmentations for the two views** – the loss becomes zero because the model can trivially match the inputs.  
2. **Omitting normalisation** – dot‑product similarity then depends on vector magnitude, leading to unstable training.  
3. **Using a tiny batch without a memory bank** – insufficient negatives cause collapse to a constant vector.  
4. **Setting τ too low** – gradients become dominated by a few hard negatives, causing divergence.  
5. **Applying augmentations that destroy semantic content** (e.g., extreme cropping) – positives no longer share the same class semantics, hurting alignment.  

## How interviewers test this  

*Typical question*: “Explain the InfoNCE loss used in SimCLR and how you would choose the temperature.”  
A strong answer: define the loss mathematically, describe the role of the temperature, mention the trade‑off between hard‑negative emphasis and gradient stability, and cite a practical tuning range (0.07‑0.2).  
*Follow‑up*: “What if you cannot fit a batch of 1024 images on your GPU?” – discuss alternatives such as a momentum encoder with a queue (MoCo), memory‑efficient large‑batch tricks, or using multiple GPUs with synchronized batch norm.  
Another common prompt: “Design a data‑augmentation pipeline for contrastive learning on satellite imagery.” – expect the candidate to adapt colour jitter, random rotation, and spatial cutouts while preserving geographic semantics.  

Interviewers also probe understanding of negative sampling: “Why are all other images in the batch treated as negatives, and what are the risks of false negatives?” – a good answer mentions that false negatives (different views of the same semantic class) reduce alignment, and mitigation strategies include using class‑aware sampling or a memory bank that tracks similarity over time.

## Frequently asked questions  

### How does InfoNCE differ from a standard cross‑entropy loss?  
InfoNCE is a *self‑supervised* contrastive loss that treats each anchor‑positive pair as a multi‑class classification problem where the classes are the other samples in the batch. Standard cross‑entropy requires explicit class labels.

### Why is a projection head needed during training but discarded at test time?  
The projection head maps features to a space where the contrastive objective is easier to optimise (often higher dimensional). The backbone learns useful representations; removing the head yields a more compact, task‑agnostic embedding.

### Can I use a pretrained supervised model as the backbone for contrastive learning?  
Yes. Starting from supervised weights can accelerate convergence, but the model may retain label‑specific biases. Fine‑tuning with contrastive loss can improve robustness and transferability.

### What is the role of a memory bank or momentum encoder?  
They provide a larger set of negatives than the current batch, mitigating the need for huge batch sizes. A momentum encoder updates slowly, offering stable negative embeddings across steps.

### How do I detect if the model has collapsed to a constant vector?  
Monitor the average pairwise similarity of embeddings; if it approaches 1 for all pairs, the representation has collapsed. Early‑stopping with validation curves or checking alignment‑uniformity metrics can catch this early.  

---  

*Related reading*: [Contrastive Learning for Representation Learning](/library/interview-questions/contrastive-learning-representations/), [Learning rate schedules for deep networks](/library/concepts/learning-rate-schedules-deep-networks/).
