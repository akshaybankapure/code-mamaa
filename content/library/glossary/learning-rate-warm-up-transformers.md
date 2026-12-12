---
title: Learning rate warm‑up for transformers
description: Learn how transformer models use a linear warm‑up followed by decay learning‑rate schedule, with code and interview relevance.
track: deep-learning
updated: 2026-12-10
review: passed
---
Learning rate warm‑up for transformers is a schedule that starts training with a small learning rate, linearly increases it to a peak, then decays it, typically with a cosine or linear function. It stabilises early optimisation steps and improves convergence for deep attention models.  

## Explanation  
During pre‑training, the optimiser receives gradients that are noisy and of varying magnitude. A small initial learning rate prevents large weight updates that could destabilise the model. The linear warm‑up phase increases the rate from `lr_start` to `lr_peak` over `warmup_steps`:

```
lr_t = lr_start + (lr_peak - lr_start) * t / warmup_steps   for t <= warmup_steps
```

Afterward, the learning rate decays, often following a cosine schedule:

```
lr_t = lr_min + 0.5 * (lr_peak - lr_min) * (1 + cos(pi * (t - warmup_steps) / (total_steps - warmup_steps)))
```

This combination keeps the optimiser aggressive enough to escape poor local minima while preventing overshooting as training progresses.  

## Example  
```python
import torch
import math
from torch.optim import Adam

def lr_schedule(step, warmup=4000, total=100000, lr_max=1e-4, lr_min=1e-5):
    if step < warmup:
        return lr_min + (lr_max - lr_min) * step / warmup
    progress = (step - warmup) / (total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))

optimizer = Adam(model.parameters(), lr=lr_min)
for step, batch in enumerate(train_loader):
    loss = model(batch)
    loss.backward()
    optimizer.step()
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr_schedule(step)
    optimizer.zero_grad()
```

With `warmup=4000` and `total=100000`, the learning rate rises from `1e-5` to `1e-4` over the first 4000 steps, then follows a cosine decay to `1e-5`.  

## Why it matters in interviews  
Interviewers often ask how to initialise training for large transformers. Demonstrating knowledge of warm‑up and decay shows understanding of optimisation dynamics and practical training tricks. It also signals familiarity with common hyperparameter schedules used in state‑of‑the‑art models like BERT and GPT.  

## Related terms  
- **Learning‑rate scheduler** – generic framework for adjusting `lr` during training.  
- **Cosine decay** – a specific decay shape that smoothly decays from a maximum to a minimum following a cosine curve.  
- **Adam optimiser** – adaptive optimiser often paired with warm‑up.  
- **Gradient clipping** – technique to prevent exploding gradients, complementary to warm‑up.  
- **Weight decay** – L2 regularisation applied during optimisation.  

## Frequently asked questions  
### What happens if I skip warm‑up?  
Training may diverge or converge slowly because early gradients are large and unscaled, especially with large models and high batch sizes.  

### Can I use a constant learning rate instead?  
A constant rate can work if the model is small or pre‑trained, but for deep transformers it usually leads to sub‑optimal minima or instability.  

### How do I choose warm‑up steps?  
Typical values are 5–10 % of total steps; empirical tuning on a validation set is recommended, but 4000 steps is a common default for BERT‑style models.
