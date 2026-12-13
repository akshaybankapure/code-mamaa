---
title: Contrastive loss variants (NT-Xent, InfoNCE)
description: Learn the intuition, derivation, temperature role, and sampling strategies of NT‑Xent and InfoNCE contrastive losses, with examples, trade‑offs, and...
track: deep-learning
updated: 2026-12-13
review: flagged
---
Contrastive learning trains representations by pulling together positive pairs and pushing apart negatives. NT‑Xent and InfoNCE are the most common formulations; they differ mainly in how they normalise over negatives and in the temperature scaling that controls the hardness of the penalty. Understanding these variants is essential for designing self‑supervised vision or language models that scale to large batch sizes or memory banks.

## Intuition  

In a contrastive task each anchor sample *x* has one or more positives *{x⁺}* (e.g., another view of the same image) and many negatives *{x⁻}* (different images). The goal is to learn an encoder *f* such that the similarity between *f(x)* and *f(x⁺)* is higher than between *f(x)* and any *f(x⁻)*.  

NT‑Xent (Normalized Temperature‑scaled Cross‑Entropy) treats the set of negatives as a softmax denominator, turning the problem into a multi‑class classification where the correct class is the positive. The temperature τ sharpens or smooths the softmax, effectively controlling how much emphasis is placed on hard negatives.  

InfoNCE (Information‑Noise Contrastive Estimation) originates from mutual‑information estimation. It also uses a softmax over negatives, but the loss is interpreted as a lower bound on the mutual information between two views. In practice the formula is identical to NT‑Xent; the distinction lies in the theoretical framing and in common sampling tricks such as using a memory bank (MoCo) or large‑batch negatives (SimCLR).

Both losses rely on a similarity function *s(u, v)*, typically cosine similarity after L2 normalisation:  

`sim(u, v) = (u / ||u||) · (v / ||v||)`

The temperature τ appears as a divisor inside the exponential, scaling the logits before the softmax.

## How it works  

1. **Encode two augmented views**  
   For each raw sample *x* draw two stochastic augmentations *xᵢ* and *xⱼ*. Pass them through the same encoder *f* (often a CNN or a transformer) to obtain embeddings *zᵢ = f(xᵢ)* and *zⱼ = f(xⱼ)*.  

2. **Normalise embeddings**  
   `ẑᵢ = zᵢ / ||zᵢ||` and `ẑⱼ = zⱼ / ||zⱼ||`. Normalisation makes cosine similarity equivalent to dot product.  

3. **Compute pairwise similarities**  
   For a batch of size *N*, construct a *2N × 2N* similarity matrix *S* where `S_ab = sim(ẑ_a, ẑ_b)`. The diagonal entries are self‑similarities and are ignored.  

4. **Form logits with temperature**  
   `logit_ab = S_ab / τ`. A lower τ yields larger logits, making the softmax distribution more peaked.  

5. **Define positive pairs**  
   Each sample has exactly one positive in the batch: the other view of the same instance. For index *k* (0‑based) the positive index is *k+N* if *k < N*, otherwise *k‑N*.  

6. **Compute NT‑Xent / InfoNCE loss**  
   For each anchor *i* the denominator sums over all *2N‑1* other samples:  

`L_i = -log ( exp(logit_{i, pos(i)}) / Σ_{j≠i} exp(logit_{i, j}) )`

   The total loss is the average over all anchors:  

`L = (1 / 2N) Σ_i L_i`

   This is exactly the cross‑entropy between the softmax distribution over negatives and a one‑hot target that marks the positive.  

7. **Gradient step**  
   Back‑propagate *L* through *f*. In practice a projection head *g* (a small MLP) sits on top of *f* during training and is discarded at inference, as shown in SimCLR.  

**Temperature selection**  
τ is a hyperparameter, typically in the range 0.05–0.2 for image data. Smaller τ emphasises hard negatives, which can improve representation quality but may cause instability if the batch contains many near‑duplicates.  

**Sampling strategies**  

| Strategy | Description | Typical use case |
|----------|-------------|------------------|
| Large batch (SimCLR) | All other examples in the same batch act as negatives. Requires GPU memory for *N*≈4‑8 k. | Vision pre‑training where batch size can be scaled with distributed training. |
| Memory bank (MoCo) | A queue stores embeddings from previous batches; negatives are sampled from the queue. | Situations with limited batch size or when using a slower encoder. |
| Cross‑device negatives | Negatives are gathered across multiple GPUs via all‑reduce. | Distributed training to increase effective batch size without enlarging per‑GPU memory. |
| Hard negative mining | Select a subset of negatives with highest similarity to the anchor. | When the dataset is small and many easy negatives dominate the loss. |

The loss itself does not change; only the set over which the denominator is computed varies.

## Worked example  

Below is a minimal NumPy implementation of NT‑Xent for a batch of four images, using cosine similarity and τ = 0.1.

```python
import numpy as np

def l2_normalize(x, axis=1, eps=1e-10):
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / (norm + eps)

def nt_xent(z, tau=0.1):
    """z shape: (2N, D) where consecutive rows are two views of the same sample."""
    z = l2_normalize(z)
    sim_matrix = np.dot(z, z.T)               # cosine similarity
    np.fill_diagonal(sim_matrix, -np.inf)     # exclude self‑similarity
    logits = sim_matrix / tau

    N = z.shape[0] // 2
    loss = 0.0
    for i in range(2 * N):
        pos = i + N if i < N else i - N       # index of positive view
        numerator = np.exp(logits[i, pos])
        denominator = np.exp(logits[i]).sum()
        loss += -np.log(numerator / denominator)
    return loss / (2 * N)

# synthetic embeddings for 4 samples (8 views)
np.random.seed(0)
emb = np.random.randn(8, 128)
print("NT‑Xent loss:", nt_xent(emb, tau=0.1))
```

Running this script prints a scalar loss (≈2.3 for the random seed). In a real training loop the embeddings would come from a CNN encoder, and the loss would be back‑propagated with an optimiser such as Adam.

## When to use it and trade‑offs  

| Scenario | Preferred variant / sampling | Why |
|----------|------------------------------|-----|
| Large‑scale image pre‑training with many GPUs | NT‑Xent with cross‑device negatives (SimCLR style) | Simpler implementation; all negatives are fresh embeddings, no stale memory. |
| Limited GPU memory or small batch size | InfoNCE with a memory bank (MoCo) | Queue provides a large, diverse negative set without increasing batch size. |
| Text or multimodal contrastive models | NT‑Xent with temperature annealing | Temperature can be scheduled (see [learning rate schedulers in practice](/library/concepts/learning-rate-schedulers-practice/)) to stabilise early training. |
| Datasets with many near‑duplicate samples | Hard‑negative mining + larger τ | Hard negatives prevent collapse; a higher τ avoids over‑penalising very similar negatives. |
| Need for mutual‑information interpretation | InfoNCE (theoretical bound) | Provides a principled estimate of I(x; x′) useful for research papers. |

**Trade‑offs**  

- **Batch size vs memory bank**: Larger batches give fresher negatives but demand more memory; memory banks are cheaper but introduce stale embeddings that may bias the gradient.  
- **Temperature sensitivity**: τ too low leads to gradient explosion; τ too high yields a near‑uniform distribution and weak learning.  
- **Projection head**: Adding a non‑linear head improves optimisation but adds parameters; removing it at inference reduces latency.  

## Common mistakes  

1. **Including the anchor in its own denominator** – forgetting to mask the diagonal yields a trivial loss of zero.  
2. **Using dot product without normalisation** – the scale of embeddings then interacts with τ, making the loss highly sensitive to weight decay or learning‑rate changes.  
3. **Mismatched view pairing** – if augmentations are not paired correctly, each sample may have multiple positives, breaking the one‑positive assumption and causing under‑estimation of the loss.  
4. **Stale memory‑bank updates** – updating the queue with unnormalised embeddings or forgetting to enqueue/dequeue correctly leads to inconsistent similarity scores.  
5. **Over‑tuning τ** – treating τ as a learning‑rate parameter and adjusting it per step often harms convergence; it is usually set once or annealed slowly.  

## How interviewers test this  

*Typical question*: “Explain the NT‑Xent loss used in SimCLR. How does the temperature parameter affect training?”  

A strong answer should:  

- Define the loss mathematically, showing the softmax over all other examples in the batch.  
- Clarify that each sample has exactly one positive and *2N‑1* negatives.  
- Explain that τ scales the logits, with lower values sharpening the distribution and emphasising hard negatives, while higher values smooth it.  
- Mention practical ranges (≈0.05–0.2) and the need to tune τ jointly with batch size.  

*Follow‑up*: “What are the pros and cons of using a memory bank versus large batches?”  

A good response contrasts freshness of negatives, memory requirements, and stale‑embedding bias, and cites MoCo vs SimCLR as concrete examples.  

Interviewers may also ask to sketch a short code fragment or to reason about the effect of removing the projection head, expecting the candidate to link it to representation collapse and to the role of the head as a “bottleneck”.  

## Frequently asked questions  

### How does NT‑Xent differ from a standard cross‑entropy loss?  
Both use a softmax and a one‑hot target, but NT‑Xent’s classes are the other samples in the batch rather than predefined categories. The logits are similarity scores, not linear classifier outputs.

### Why is cosine similarity preferred over Euclidean distance?  
Cosine similarity is scale‑invariant after L2 normalisation, making the loss independent of embedding magnitude and allowing τ to control hardness uniformly.

### Can I use more than one positive per anchor?  
Yes; the supervised contrastive loss extends NT‑Xent to multiple positives. The denominator then includes all positives in the numerator, changing the target distribution.

### Does the temperature affect the mutual‑information bound of InfoNCE?  
The bound is tightest as τ → 0, but in practice τ is kept finite to avoid numerical instability; the bound still holds up to a constant factor.

### Is it necessary to apply weight decay when training with contrastive loss?  
Weight decay helps prevent embedding norms from growing, which would otherwise interact with τ. It is commonly used together with a projection head.  

---  

*Related concepts*: see [self‑supervised vision pretraining: SimCLR vs MoCo](/library/concepts/self-supervised-vision-pretraining/) for a broader comparison of sampling strategies, and [attention mechanism explained](/library/concepts/attention-mechanism/) for how similarity scores are computed in transformer‑based contrastive models.
