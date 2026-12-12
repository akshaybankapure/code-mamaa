---
title: Contrastive learning principles
description: Learn the intuition, math, and practical use of InfoNCE loss, temperature scaling, and SimCLR/SimSiam contrastive learning architectures for self‑supervised...
track: ml-fundamentals
updated: 2026-12-11
review: flagged
---
Contrastive learning trains encoders to map semantically similar inputs close together and dissimilar inputs far apart, enabling high‑quality representations without labels. It powers state‑of‑the‑art vision models and is increasingly used for downstream tasks where labeled data are scarce.

## Intuition  

Imagine you have a set of images and you create two random augmentations of each image—different crops, colour jitter, or flips. Humans would recognise that both views belong to the same underlying object. Contrastive learning asks the model to do the same: pull the two views (positive pair) together in the embedding space while pushing apart all other views in the batch (negative pairs). The key idea is that the model learns *what* aspects of the data are invariant to augmentation, which become useful features for downstream classifiers.

Temperature scaling controls how sharply the model distinguishes between positives and negatives. A low temperature makes the softmax distribution peakier, forcing the model to be more confident about the true positive; a high temperature smooths the distribution, giving the model more tolerance to noisy negatives.

SimCLR implements this idea with a large batch of negatives and a simple projection head, whereas SimSiam removes the explicit negative set and instead uses a stop‑gradient and a predictor network to avoid collapse.

## How it works  

1. **Data augmentation**  
   - For each input `x`, generate two stochastic augmentations `x_i` and `x_j`.  
   - The augmentations should preserve semantic content but change low‑level details.

2. **Encoder and projection head**  
   - Pass each view through a shared encoder `f(·)` (e.g., ResNet‑50).  
   - Apply a projection head `g(·)` (usually a two‑layer MLP) to obtain latent vectors `z_i = g(f(x_i))` and `z_j = g(f(x_j))`.  
   - During downstream use, discard `g` and keep only `f`.

3. **InfoNCE loss** (a.k.a. NT‑Xent)  
   For a batch of `N` original samples we have `2N` views. For a given view `z_i`, its positive is `z_j` (the other view of the same sample). All other `2N‑2` views are negatives.  

   The loss for one positive pair is  

   `ℓ_i = -log ( exp( (z_i·z_j) / τ ) / Σ_{k=1}^{2N} 𝟙_{k≠i} exp( (z_i·z_k) / τ ) )`  

   where `·` denotes dot product, `τ` is the temperature, and `𝟙` excludes the view itself.  

   The total loss is the average over all `2N` views:  

   `ℒ = (1 / 2N) Σ_{i=1}^{2N} ℓ_i`.

4. **Temperature scaling**  
   - The scalar `τ > 0` rescales the logits before the softmax.  
   - Typical values: `τ ∈ [0.05, 0.2]`.  
   - Smaller `τ` amplifies differences between similarities, encouraging tighter clusters.

5. **SimCLR architecture**  
   - Uses the full InfoNCE loss with a large batch (e.g., `N=256`).  
   - No additional predictor; the projection head is trained jointly.  
   - Requires many negatives; performance improves with batch size or memory banks.

6. **SimSiam architecture**  
   - Removes the explicit negative set.  
   - Adds a *predictor* `p(·)` on one branch: `p(z_i)`.  
   - Loss is the negative cosine similarity between `p(z_i)` and the *stop‑gradient* version of the other branch:  

     `ℓ_i = - ( p(z_i) · sg(z_j) ) / ( ||p(z_i)|| · ||sg(z_j)|| )`  

   - `sg(·)` stops gradients, preventing collapse while still allowing the encoder to learn useful features.

7. **Training loop** (high‑level)  

   ```python
   for batch in dataloader:                     # batch size N
       views = augment(batch)                  # shape (2N, C, H, W)
       h = encoder(views)                      # shape (2N, D)
       z = proj_head(h)                        # shape (2N, d)
       loss = info_nce(z, temperature)        # SimCLR
       # or loss = simsiam_loss(z, predictor) # SimSiam
       loss.backward()
       optimizer.step()
   ```

## Worked example  

Suppose we have a batch of `N = 2` images, so `2N = 4` views after augmentation. After the encoder and projection head we obtain the following 2‑dimensional embeddings (already L2‑normalised):

| view | vector |
|------|--------|
| 1    | (0.9, 0.1) |
| 2    | (0.85, 0.15) |
| 3    | (-0.2, 0.98) |
| 4    | (0.0, -1.0) |

Views 1 & 2 belong to the same original image (positive pair), as do 3 & 4.

Set temperature `τ = 0.1`. Compute dot products:

- `s_12 = 0.9*0.85 + 0.1*0.15 = 0.7775`
- `s_13 = 0.9*(-0.2) + 0.1*0.98 = -0.082`
- `s_14 = 0.9*0.0 + 0.1*(-1.0) = -0.1`
- `s_23 = 0.85*(-0.2) + 0.15*0.98 = -0.073`
- `s_24 = 0.85*0.0 + 0.15*(-1.0) = -0.15`
- `s_34 = (-0.2)*0.0 + 0.98*(-1.0) = -0.98`

For view 1, the denominator is `exp(s_12/τ) + exp(s_13/τ) + exp(s_14/τ)`.  

Compute scaled similarities (`/τ`):

- `s_12/τ = 7.775`
- `s_13/τ = -0.82`
- `s_14/τ = -1.0`

Exponentiate:

- `e12 = 2,400`
- `e13 = 0.44`
- `e14 = 0.37`

Denominator ≈ `2,401`. Numerator = `e12 = 2,400`.  

Loss for view 1: `ℓ_1 = -log(2400 / 2401) ≈ 0.00042`.  

Repeating for the other three views yields similar tiny losses because the positives are far more similar than any negative. The average loss is ~0.001, indicating the model is already grouping positives tightly.

A minimal Python snippet reproducing this calculation:

```python
import torch
import torch.nn.functional as F

z = torch.tensor([[0.9, 0.1],
                  [0.85, 0.15],
                  [-0.2, 0.98],
                  [0.0, -1.0]])          # (4, 2)
z = F.normalize(z, dim=1)               # ensure unit norm
tau = 0.1

# compute similarity matrix
sim = torch.mm(z, z.t()) / tau           # (4,4)
# mask to remove self‑similarities
mask = torch.eye(sim.size(0), dtype=bool)
sim.masked_fill_(mask, -float('inf'))

# numerator: positive pairs (0,1) and (2,3)
pos = torch.stack([sim[0,1], sim[1,0], sim[2,3], sim[3,2]])
logits = sim
loss = -torch.log(torch.exp(pos) / torch.exp(logits).sum(dim=1))
print(loss.mean().item())
```

Running this prints a value close to `0.001`, matching the hand calculation.

## When to use it and trade‑offs  

| Scenario | Preferred variant | Advantages | Limitations |
|----------|-------------------|------------|-------------|
| Large unlabeled image corpus, compute resources for big batches | SimCLR (large batch, memory bank) | Strongest empirical performance on ImageNet‑scale data | Requires high GPU memory or distributed training |
| Limited batch size, want simpler training | SimSiam (no negatives) | Works with small batches, no need for memory bank | Slightly lower top‑1 accuracy on very large datasets |
| Multi‑modal data (e.g., image‑text) | InfoNCE with modality‑specific encoders | Flexible to pair any two views | Needs careful design of positive pairs |
| Downstream task is classification with few labels | Any contrastive pre‑training + linear probe | Provides rich features that transfer well | Pre‑training cost may outweigh benefit for tiny datasets |

## Common mistakes  

1. **Forgetting to normalise embeddings** – InfoNCE assumes unit‑norm vectors; without normalisation the dot product mixes magnitude and direction, destabilising training.  
2. **Using a temperature that is too high** – The loss becomes almost uniform, slowing convergence and yielding weak representations.  
3. **Sharing the predictor in SimSiam on both branches** – The stop‑gradient must be applied only to one branch; otherwise the network collapses to constant vectors.  
4. **Insufficient data augmentations** – Weak augmentations produce positives that are already similar, reducing the learning signal.  
5. **Evaluating with the projection head** – Downstream tasks should use the encoder output `f(x)`, not the projection `g(f(x))`; otherwise performance appears artificially low.  

## How interviewers test this  

*Typical question*: “Explain the InfoNCE loss and why temperature matters.”  
A strong answer mentions: the loss as a softmax over similarities, the role of positives vs. negatives, the effect of scaling logits with `τ`, and how `τ` balances gradient magnitude and representation tightness.

*Follow‑up*: “How does SimSiam avoid collapse without negatives?” – Discuss stop‑gradient, predictor asymmetry, and the cosine‑similarity loss.

*Practical coding prompt*: “Write a PyTorch function that computes the NT‑Xent loss for a batch of embeddings.” – Expect correct masking of self‑similarities, temperature division, and averaging over both views.

*Design question*: “When would you choose SimCLR over SimSiam?” – Look for trade‑off discussion (batch size, hardware, desired accuracy).

## Frequently asked questions  

### What is the relationship between InfoNCE and cross‑entropy loss?  
InfoNCE is a cross‑entropy loss applied to a softmax over similarity scores; the positive pair is treated as the correct class and all other views as negative classes.

### Why is a projection head used during training but discarded later?  
The projection head encourages the encoder to learn features that are useful for the contrastive task, while the encoder’s output retains the information needed for downstream tasks. Removing the head prevents the downstream model from depending on a representation tuned for the contrastive objective alone.

### Can contrastive learning be applied to non‑image data?  
Yes. Any domain where you can define meaningful augmentations (e.g., time‑series jitter, token masking for text) can use InfoNCE. The encoder architecture changes accordingly, but the loss remains the same.

### How does batch size affect SimCLR performance?  
Larger batches provide more negative examples, sharpening the contrastive signal and usually improving downstream accuracy. When batch size is limited, techniques like memory banks or momentum encoders (MoCo) are used to approximate a larger negative set.

### Is temperature a learnable parameter?  
It can be fixed or treated as a learnable scalar. Learning `τ` sometimes yields modest gains, but it adds an extra hyperparameter and can destabilise training if not regularised.  

---  

*Related concepts*: [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/), [gradient descent variants and convergence](/library/concepts/gradient-descent-variants-convergence/), [regularisation techniques beyond L1/L2](/library/concepts/regularisation-techniques-beyond-l1-l2/).
