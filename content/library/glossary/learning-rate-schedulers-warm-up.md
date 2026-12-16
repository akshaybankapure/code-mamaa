---
title: Learning rate schedulers and warm‑up strategies
description: Learn how step, cosine, and linear warm‑up schedules improve training stability, see formulas and code, and why interviewers care about them
track: deep-learning
updated: 2026-12-10
review: flagged
---
Learning rate schedulers and warm‑up strategies are techniques that adjust the optimiser’s step size during training. Warm‑up gradually increases the learning rate from a small initial value to the target value, while step, cosine, and linear schedules decay the rate after warm‑up.  

## Explanation  
Warm‑up mitigates large gradient spikes at the start of training, especially when using adaptive optimisers like Adam. A common warm‑up formula is  
`lr_t = lr_max * (t / T_warm)`  
where `t` is the current step and `T_warm` the number of warm‑up steps.  

After warm‑up, the learning rate can follow different decay patterns:  
* **Step decay**: `lr_t = lr_max * γ^{floor(t / T_step)}` with decay factor `γ` (e.g. 0.1).  
* **Cosine decay**: `lr_t = lr_min + 0.5*(lr_max - lr_min)*(1 + cos(π * t / T_total))`.  
* **Linear decay**: `lr_t = lr_max * (1 - t / T_total)`.  
These schedules reduce the learning rate smoothly or abruptly, helping the optimiser converge to a sharper minimum.  

## Example  
```python
import torch, math
steps = 10000
warmup = 2000
lr_max = 1e-3
lr_min = 1e-5

def lr_schedule(step):
    if step < warmup:
        return lr_max * step / warmup
    t = step - warmup
    T = steps - warmup
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t / T))

# usage in an optimiser
opt = torch.optim.Adam(model.parameters(), lr=lr_max)
for step in range(steps):
    opt.param_groups[0]['lr'] = lr_schedule(step)
    loss.backward()
    opt.step()
    opt.zero_grad()
```  

## Why it matters in interviews  
Interviewers ask about warm‑up to assess understanding of optimiser dynamics and training stability. Knowing when to use step, cosine, or linear decay demonstrates awareness of convergence behaviour and practical training pipelines. Candidates should explain trade‑offs, such as sharper minima with cosine versus faster early progress with step decay.  

## Related terms  
- **Learning rate schedulers in practice** – overview of common schedulers and their use cases.  
- **Adam optimiser hyperparameters and their impact** – how learning rate interacts with Adam’s β values.  
- **Gradient clipping techniques for RNNs** – another method to stabilise training.  
- **Weight decay vs L2 regularisation in optimisers** – regularisation that often co‑occurs with LR schedules.  
- **Early stopping criteria and validation curves** – complementary to learning‑rate decay for preventing overfitting.  

## Frequently asked questions  
### What is the difference between warm‑up and learning‑rate decay?  
Warm‑up increases the learning rate from a small start value to the target, stabilising early gradients. Decay reduces the learning rate after warm‑up to fine‑tune the model.  

### When should I use cosine decay over step decay?  
Cosine decay provides a smooth, non‑abrupt reduction, which can lead to better generalisation in large‑scale training. Step decay is simpler and may be preferable for quick experiments or when a sharp drop is desired.  

### Can warm‑up be omitted if I use Adam?  
Adam’s adaptive moments already dampen large gradients, so warm‑up is less critical. However, for very deep models or large batch sizes, a short warm‑up still helps avoid initial instability.
