---
title: Learning rate schedules for deep networks
description: Learn the math, intuition, and code for cosine decay, step decay, and cyclic learning rate schedules, plus interview tips and common pitfalls.
track: ml-coding
updated: 2026-12-23
review: flagged
---
What learning‑rate schedules are is a set of deterministic rules that change the optimizer’s step size during training. They matter because the right schedule can accelerate convergence, avoid plateaus, and improve final generalisation, especially for deep networks where a constant learning rate is rarely optimal.

## Intuition

Training a deep network is like descending a noisy hill. Early on you want large steps to move quickly out of the basin; later you need finer steps to settle into a narrow valley. A schedule encodes this intuition by shrinking (or varying) the learning rate over epochs.  

*Step decay* mimics a staircase: after a fixed number of epochs the learning rate drops abruptly, reflecting the belief that the optimisation landscape has changed enough to merit a slower pace.  

*Cosine decay* treats the learning rate as a smooth half‑cosine curve from an initial value down to a minimum, providing a gentle taper that reduces abrupt shocks to the optimiser.  

*Cyclic learning rates* (CLR) invert the intuition: they periodically increase and decrease the rate, allowing the optimiser to escape shallow minima and explore more aggressively before settling again. This can be useful when the loss surface is highly non‑convex or when you have limited epochs.

All three aim to balance exploration (large steps) and exploitation (small steps) without manual retuning.

## How it works

### Step decay

1. Choose an initial learning rate `η0`, a decay factor `γ` (0 < γ < 1), and a step size `S` (epochs).  
2. At epoch `t`, compute  

```
η(t) = η0 * γ^{ floor(t / S) }
```  

The floor function counts how many full steps have passed; each time it increments, the learning rate is multiplied by `γ`.

### Cosine decay

1. Define total training epochs `T`, initial learning rate `η0`, and optional minimum `η_min`.  
2. For epoch `t` (0‑based), compute  

```
η(t) = η_min + 0.5 * (η0 - η_min) * (1 + cos(π * t / T))
```  

The cosine term varies from 1 to -1, so the learning rate smoothly drops from `η0` to `η_min`. If `η_min = 0`, the schedule ends at zero.

A common variant adds a warm‑up phase: linearly increase from 0 to `η0` over `W` epochs before applying the cosine curve.

### Cyclic learning rates (triangular policy)

1. Set lower bound `η_low`, upper bound `η_high`, and cycle length `C` (in iterations or epochs).  
2. Compute the position within the cycle:  

```
cycle = floor(1 + t / (2*C))
x = abs(t / C - 2*cycle + 1)
```  

3. Learning rate is  

```
η(t) = η_low + (η_high - η_low) * max(0, (1 - x))
```  

The result is a triangle wave that rises from `η_low` to `η_high` and back each cycle. The *triangular2* variant halves the amplitude after each cycle, and *exp_range* multiplies the amplitude by `γ^{t}`.

All three schedules can be implemented via PyTorch’s `torch.optim.lr_scheduler` or manually in a training loop.

## Worked example

Suppose we train a ResNet‑18 on CIFAR‑10 for 100 epochs with SGD (momentum 0.9) and an initial learning rate of 0.1.

```python
import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms, models

# data loader (omitted for brevity)
model = models.resnet18(num_classes=10)
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

# 1) Step decay: drop by 0.1 every 30 epochs
step_sched = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

# 2) Cosine decay with warm‑up of 5 epochs
cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=95, eta_min=0)

# 3) Cyclic LR: triangular policy, range [0.01, 0.1], cycle length 10 epochs
clr_sched = optim.lr_scheduler.CyclicLR(
    optimizer, base_lr=0.01, max_lr=0.1, step_size_up=5, step_size_down=5, mode='triangular'
)

for epoch in range(100):
    # train_one_epoch(model, optimizer, loader)  # placeholder
    # Step the scheduler at epoch end (except CLR which steps per batch)
    step_sched.step()
    cosine_sched.step()
    # CLR would be called after each batch: clr_sched.step()
    print(f'Epoch {epoch:3d} | step {optimizer.param_groups[0]["lr"]:.5f}')
```

Running this prints a decreasing learning rate for step and cosine schedules, while the cyclic schedule oscillates between 0.01 and 0.1 every 10 epochs. Observe how the loss curve often mirrors these patterns: sharp drops after a step decay, smoother decline with cosine, and occasional spikes with CLR that can help escape plateaus.

## When to use it and trade‑offs

| Schedule | Typical use case | Pros | Cons |
|----------|------------------|------|------|
| Step decay | Standard image classification, when training budget is long and you want a simple, well‑understood schedule. | Easy to implement; works reliably with SGD. | Abrupt changes can destabilise momentum; hyper‑parameters (`γ`, `S`) need tuning. |
| Cosine decay | Vision Transformers, large‑scale pre‑training, or any setting where a smooth annealing is preferred. | No sudden shocks; works well with warm‑up; often yields better final accuracy. | Requires knowledge of total epochs; less flexible if you stop early. |
| Cyclic LR | Small‑data regimes, hyper‑parameter search, or when you suspect many local minima. | Encourages exploration; can reduce need for manual LR tuning; useful for rapid prototyping. | May increase training time; risk of overshooting optimum if bounds are poorly chosen. |

Choosing a schedule is also linked to other techniques such as early‑stopping ([Early‑Stopping with Validation Curves](/library/concepts/early-stopping-with-validation-curves/)) and gradient clipping for recurrent nets ([Gradient Clipping for Recurrent Nets](/library/concepts/gradient-clipping-for-recurrent-nets/)).

## Common mistakes

1. **Mismatched warm‑up length** – starting cosine decay before the model has warmed up can cause a premature drop to near‑zero learning rates.  
2. **Applying step decay after every epoch** – forgetting to set `step_size` correctly leads to an exponential decay that is too fast.  
3. **Using CLR with batch‑norm momentum unchanged** – large learning‑rate swings can destabilise running statistics; consider fixing batch‑norm momentum or using a slower schedule.  
4. **Ignoring total‑epoch knowledge** – cosine decay assumes a known `T`; stopping early leaves the learning rate higher than intended, potentially harming convergence.  
5. **Setting CLR bounds too wide** – an upper bound far above the optimal LR can cause divergence, especially with adaptive optimisers like Adam.

## How interviewers test this

*Typical question*: “Explain three learning‑rate schedules and when you would pick each.”  
A strong answer: define each schedule, give the core formula, describe the intuition, and mention a concrete scenario (e.g., cosine for transformer pre‑training, step for ResNet‑50, CLR for quick prototyping).  

*Follow‑ups*:  
- “How does warm‑up interact with cosine decay?” – discuss linear ramp‑up before the cosine curve and why it stabilises early training.  
- “What would you change if you switched from SGD to Adam?” – note that Adam’s adaptive scaling reduces sensitivity to the exact schedule, but a warm‑up is still beneficial.  
- “Can you implement a custom scheduler in PyTorch?” – outline subclassing `torch.optim.lr_scheduler._LRScheduler` and overriding `get_lr`.  

Interviewers may also present a plot of loss vs. epoch and ask which schedule likely generated it, probing the candidate’s ability to read learning‑rate dynamics.

## Frequently asked questions

### How does warm‑up improve cosine decay?
Warm‑up linearly increases the learning rate from zero to `η0` over the first `W` epochs, preventing large initial updates that could destabilise deep models. After warm‑up the cosine curve takes over, ensuring a smooth annealing.

### Is cyclic LR compatible with Adam?
Yes, but because Adam already adapts per‑parameter step sizes, the amplitude of the cycle should be smaller (e.g., 2‑3× rather than 10×) to avoid excessive variance.

### Can I combine step decay and cosine decay?
A common hybrid is to use step decay to drop the overall scale at major milestones and apply cosine decay within each segment, effectively resetting the cosine curve after each step.

### What metric should I monitor to decide if a schedule is working?
Track validation loss or accuracy; a well‑chosen schedule typically shows a monotonic improvement or at least a plateau after the learning rate has been reduced. Sudden spikes after a step may indicate too aggressive a decay factor.

### How many epochs do I need to know for cosine decay?
You need an estimate of the total training budget. If you stop early, you can either recompute the schedule on‑the‑fly or switch to a simple decay (e.g., linear) for the remaining epochs.

### Does the batch size affect the choice of schedule?
Larger batches often allow a higher base learning rate, which may require a longer warm‑up or a slower decay (larger `γ` for step decay). The linear scaling rule can guide the initial `η0`, after which the same schedule formulas apply.
