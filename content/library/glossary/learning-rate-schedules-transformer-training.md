---
title: Learning rate schedules for transformer training
description: Learn the key learning‑rate schedules used in transformer training, how they affect convergence, and why they matter in technical interviews
track: ml-fundamentals
updated: 2026-12-15
review: passed
---
Learning‑rate schedules control how the step size in gradient descent changes over training. In transformer training, common schedules—step decay, cosine annealing, and warm‑up—balance rapid initial progress with stable convergence, directly impacting model quality and training time.  

## Explanation  
Step decay reduces the learning rate by a fixed factor after a set number of epochs or iterations:  
`lr_t = lr_0 * decay_factor ^ floor(t / step_size)`.  
Cosine annealing follows a cosine curve, starting at `lr_0` and ending near zero:  
`lr_t = lr_min + 0.5 * (lr_0 - lr_min) * (1 + cos(pi * t / T))`.  
Warm‑up gradually increases the learning rate from a small value to `lr_0` over `warmup_steps`:  
`lr_t = lr_0 * t / warmup_steps` for `t < warmup_steps`.  
These schedules mitigate exploding gradients in early stages and avoid premature convergence in later stages.  

## Example  
A transformer with `lr_0 = 1e-4`, `warmup_steps = 4000`, and cosine decay over `T = 100000` steps.  
```python
import math
def lr_schedule(step):
    if step < 4000:
        return 1e-4 * step / 4000
    return 1e-6 + 0.5 * (1e-4 - 1e-6) * (1 + math.cos(math.pi * (step-4000) / 96000))
```  

## Why it matters in interviews  
Interviewers test understanding of how learning‑rate schedules influence training dynamics, especially for large‑scale language models. Knowing when to apply warm‑up or cosine decay shows awareness of practical optimisation pitfalls like vanishing or exploding gradients.  

## Related terms  
- **Learning rate** – the base step size in optimisation.  
- **Gradient descent variants** – e.g. Adam, SGD with momentum.  
- **Regularisation techniques** – weight decay, dropout.  
- **Batch size** – affects effective learning rate scaling.  
- **Warm‑up** – a specific schedule to avoid large initial updates.  
- **Cosine annealing** – a schedule that smoothly reduces the learning rate.  

## Frequently asked questions  
### What is the purpose of warm‑up in transformer training?  
Warm‑up prevents large gradient updates before the model has learned useful representations, reducing instability and improving convergence speed.  

### How does cosine annealing differ from step decay?  
Cosine annealing provides a smooth, non‑discrete decay, which can lead to better final performance and fewer hyperparameter choices compared to abrupt step drops.  

### When should I use a fixed learning rate instead of a schedule?  
A fixed rate is rarely optimal for large models; schedules are preferred to adapt to changing optimisation landscapes and to avoid over‑fitting or under‑fitting during training.
