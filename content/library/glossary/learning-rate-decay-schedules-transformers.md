---
title: Learning rate decay schedules in transformer training
description: Learn how step‑decay, cosine, and linear learning‑rate schedules work in transformer training, why interviewers ask about them, and how to implement and...
track: mlops
updated: 2026-12-13
review: passed
---
Learning‑rate decay schedules control how the optimiser step size changes over training. They adjust the base learning rate `η₀` to a time‑dependent value `η_t` to balance fast convergence and stable final optimisation.  

## Explanation  
Step‑decay reduces the learning rate by a fixed factor `γ` after every `k` epochs:  
`η_t = η₀ * γ^(⌊t/k⌋)`.  
Cosine decay follows a half‑cosine curve:  
`η_t = η_min + 0.5*(η₀-η_min)*(1+cos(π*t/T))`, where `T` is total epochs and `η_min` is the minimum rate.  
Linear decay linearly interpolates from `η₀` to `η_min`:  
`η_t = η₀ - (η₀-η_min)*(t/T)`.  

Step‑decay is simple and effective for many NLP tasks; cosine can reduce oscillations and help escape shallow minima; linear is deterministic and easy to reason about.  

## Example  
```python
import torch
import math
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

model = ...  # transformer
optimizer = AdamW(model.parameters(), lr=5e-5)

def cosine_lambda(epoch):
    T = 10  # total epochs
    return 0.5 * (1 + math.cos(math.pi * epoch / T))

scheduler = LambdaLR(optimizer, lr_lambda=cosine_lambda)

for epoch in range(10):
    train_one_epoch(...)
    scheduler.step()
    print(f"Epoch {epoch} lr={optimizer.param_groups[0]['lr']:.6f}")
```

## Why it matters in interviews  
Interviewers probe schedule choice to assess understanding of optimisation dynamics, overfitting prevention, and training stability. They expect candidates to justify a schedule based on dataset size, model depth, and convergence behaviour.  

## Related terms  
- **Learning rate warm‑up** – gradually increasing `η` at start to avoid large gradient spikes.  
- **Adaptive optimisers** – optimisers like Adam that adjust per‑parameter rates, often used with decay.  
- **Early stopping** – halting training when validation loss plateaus, complementary to decay.  
- **Gradient clipping** – limiting gradient norms to prevent exploding gradients, often paired with decay.  
- **Hyperparameter optimisation** – systematic search over learning‑rate schedules and other training knobs.  

## Frequently asked questions  
### What is the difference between step‑decay and cosine decay?  
Step‑decay applies discrete drops, while cosine decay follows a smooth sinusoidal curve, reducing oscillations and often improving final accuracy.  

### When should I use linear decay?  
Linear decay is useful when you want a predictable, monotonic reduction and when you have a fixed training budget or want to avoid the abrupt changes of step decay.  

### Can I combine warm‑up with these schedules?  
Yes, a common pattern is to warm‑up for a few epochs, then apply step, cosine, or linear decay for the remainder of training.
