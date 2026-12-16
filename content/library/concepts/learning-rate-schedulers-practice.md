---
title: Learning rate schedulers in practice
description: Learn the intuition, formulas, and trade‑offs of step, cosine, cyclic, and warm‑up learning‑rate schedulers with concrete Python examples and interview tips.
track: deep-learning
updated: 2026-12-12
review: passed
---
Learning‑rate schedulers adjust the step size of gradient‑based optimisation during training. Proper scheduling can speed convergence, avoid poor local minima, and improve final generalisation, making it a core tool for deep‑learning practitioners.

## Intuition  

A fixed learning rate treats every training iteration equally, but the optimisation landscape changes as the model learns. Early on, larger steps help escape flat regions and traverse steep slopes; later, smaller steps allow fine‑grained adjustment near a minimum. Schedulers encode this intuition by varying the learning rate according to a predefined or adaptive schedule.  

* **Step decay** mimics a piecewise‑constant schedule: after a fixed number of epochs the learning rate drops abruptly, reflecting a “coarse‑to‑fine” progression.  
* **Cosine annealing** provides a smooth, non‑linear decay that starts high, reaches a minimum at the end of a cycle, and optionally restarts. The shape resembles a half‑cosine wave, encouraging gradual slowdown.  
* **Cyclic (triangular) schedules** deliberately increase and decrease the rate within a cycle, exposing the optimiser to a range of step sizes that can help it jump out of shallow basins.  
* **Warm‑up** starts from a very low rate and linearly (or quadratically) ramps up to the target value before handing control to another schedule. This stabilises training of large models or when using adaptive optimisers such as Adam.  

All four strategies aim to balance exploration (large steps) and exploitation (small steps) without manual retuning of the base learning rate.

## How it works  

Each scheduler defines a function `lr(t)` that maps the current training step `t` (or epoch) to a learning‑rate scalar. The optimiser multiplies the raw gradient by this scalar before the parameter update.

### Step decay  

```
lr(t) = lr_0 * decay_factor ** floor(t / step_size)
```

* `lr_0` – initial learning rate.  
* `step_size` – number of epochs between drops.  
* `decay_factor` – typical values 0.1 or 0.5.  

The `floor` operation creates a staircase.

### Cosine annealing  

```
lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * t / T))
```

* `lr_max` – learning rate at the start of the cycle.  
* `lr_min` – lower bound (often 0).  
* `T` – total number of steps in the cycle (or total epochs for a single‑cycle schedule).  

When `t = T`, the cosine term becomes -1, yielding `lr_min`.  

### Cyclic (triangular)  

Let `C = step_up + step_down` be the total length of one cycle and `t_mod = t % C` the position inside the current cycle.

```
if t_mod < step_up:
    # linear increase
    lr(t) = lr_min + (lr_max - lr_min) * (t_mod / step_up)
else:
    # linear decrease
    lr(t) = lr_max - (lr_max - lr_min) * ((t_mod - step_up) / step_down)
```

* `step_up` – number of steps where the rate rises linearly.  
* `step_down` – number of steps where it falls.  
* `lr_min` / `lr_max` – bounds of the triangle.  

The shape repeats every `C` steps.

### Warm‑up (linear)  

```
lr(t) = lr_0 * t / warmup_steps   for t <= warmup_steps
lr(t) = lr_target                 for t > warmup_steps
```

* `warmup_steps` – number of steps over which the rate grows.  
* `lr_target` – the learning rate handed to the subsequent schedule (e.g., step decay).  

A quadratic warm‑up replaces the linear factor with `(t / warmup_steps)^2`.

In practice, frameworks expose these formulas via callbacks that update the optimiser each iteration. The scheduler can be composed: warm‑up → cosine → restart, etc.

## Worked example  

Below is a minimal PyTorch training loop that combines a 5‑epoch linear warm‑up with cosine annealing for the remaining 45 epochs. The example uses a tiny CNN on MNIST; the focus is on the scheduler, not model performance.

```python
import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import math

# Simple CNN (details omitted)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3, 1)
        self.fc = nn.Linear(26 * 26 * 16, 10)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)

train_loader = DataLoader(
    datasets.MNIST('.', train=True, download=True,
                   transform=transforms.ToTensor()),
    batch_size=64, shuffle=True)

model = Net()
optimizer = optim.SGD(model.parameters(), lr=0.0, momentum=0.9)

total_epochs = 50
warmup_epochs = 5
lr_max = 0.1
lr_min = 0.0

def get_lr(epoch):
    if epoch < warmup_epochs:
        # linear warm‑up
        return lr_max * (epoch + 1) / warmup_epochs
    else:
        # cosine annealing
        t = epoch - warmup_epochs
        T = total_epochs - warmup_epochs
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t / T))

criterion = nn.CrossEntropyLoss()

for epoch in range(total_epochs):
    optimizer.param_groups[0]["lr"] = get_lr(epoch)
    for x, y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch+1:02d}, lr {optimizer.param_groups[0]['lr']:.5f}, loss {loss.item():.4f}")
```

The printed learning rates start at `0.02`, rise to `0.10` after epoch 5, then follow a smooth cosine decay to near zero by epoch 50. Replacing `get_lr` with the step‑decay formula or the cyclic triangle yields the other behaviours with only a few lines changed.

## When to use it and trade‑offs  

| Scheduler | Typical use‑case | Advantages | Drawbacks |
|-----------|------------------|------------|-----------|
| Step decay | Standard image classification, when a simple schedule suffices | Easy to implement, works well with SGD | Abrupt changes can destabilise training; requires manual tuning of step size |
| Cosine annealing | Large‑scale vision or language models, especially with restarts (SGDR) | Smooth decay, often yields better final loss; restarts can escape local minima | Needs total training length `T`; may be overkill for tiny datasets |
| Cyclic (triangular) | Experiments where learning‑rate range is unknown, or when seeking regularisation effect | No need to pick a final LR; can improve generalisation | May waste epochs oscillating when a monotonic decay would converge faster |
| Warm‑up + any schedule | Transformers, large batch training, Adam with high `lr` | Prevents early divergence, stabilises batch‑norm/LayerNorm statistics | Adds extra hyper‑parameters (`warmup_steps`); longer warm‑up can slow early progress |

Choose based on model size, optimizer, and dataset. For Adam, warm‑up is almost always beneficial; for vanilla SGD on modest data, step decay often suffices.

## Common mistakes  

1. **Mismatching step units** – feeding epoch counts to a scheduler that expects iteration counts (or vice‑versa) leads to overly aggressive or negligible decay.  
2. **Zero learning rate at the end** – setting `lr_min = 0` in cosine annealing can halt weight updates before the final epoch, especially if training is stopped early. Use a small positive floor (e.g., `1e-5`).  
3. **Applying warm‑up after the optimizer has already taken a step** – the first few updates will use the default `lr` (often 0), causing a “dead” start. Initialise the optimiser with the warm‑up start value.  
4. **Ignoring batch‑size scaling** – when scaling batch size, the base learning rate often changes; forgetting to adjust the schedule can negate the intended effect.  
5. **Restarting without resetting momentum** – for SGD with momentum, a cosine restart can optionally reset momentum buffers; otherwise the optimiser may carry stale velocity into the new cycle, which can affect convergence.

## How interviewers test this  

* **Typical question** – “Explain why we use learning‑rate schedules and compare step decay with cosine annealing.”  
  *Strong answer*: defines the exploration‑exploitation trade‑off, describes the piecewise‑constant vs smooth decay formulas, mentions empirical findings (e.g., cosine often yields lower validation loss), and notes when each is preferred.  
* **Follow‑up** – “How would you implement warm‑up for a Transformer trained with Adam?”  
  Expected points: linear or quadratic ramp, number of warm‑up steps proportional to total steps (e.g., 1–5 % of total), keep `beta` values unchanged, and possibly combine with cosine thereafter.  
* **Design question** – “Given a limited compute budget, which scheduler would you pick for training a ResNet‑50 on ImageNet?”  
  Look for justification: step decay is cheap and works well; cosine with restarts may improve but adds complexity; warm‑up is recommended because of large batch size.  
* **Debugging scenario** – “Your training loss plateaus after epoch 3; learning‑rate schedule is step decay with decay factor 0.1 every 10 epochs. What could be wrong?”  
  Answer should mention that the decay may be happening too early (perhaps `step_size` set to 1 epoch), or that the initial `lr` is too low; suggest checking scheduler configuration.  

Interviewers may also ask you to write a short scheduler function on a whiteboard or to interpret a plotted learning‑rate curve.

## Frequently asked questions  

### How does cosine annealing differ from exponential decay?  
Cosine annealing provides a smooth, bounded decay that reaches a predefined minimum at the end of the cycle, while exponential decay continuously multiplies the rate by a constant factor, never truly reaching zero. Cosine’s shape often yields better final accuracy because the learning rate tapers off more gently.

### When should I combine warm‑up with step decay?  
Warm‑up is useful whenever the initial learning rate is large relative to the optimizer’s stability region—common with Adam or large batches. After warm‑up, step decay can still be applied to reduce the rate at later milestones, giving a hybrid of gradual start and coarse later adjustments.

### Do cyclic schedules act as regularisation?  
Yes. By repeatedly exposing the optimizer to higher learning rates, cyclic schedules can prevent the model from settling into sharp minima, which often correlates with better generalisation. However, the effect is dataset‑dependent and may increase training time.

### Can I use learning‑rate schedules with adaptive optimisers like Adam?  
Absolutely. Adaptive methods already scale per‑parameter updates, but a global schedule still influences the overall step magnitude. Warm‑up is especially common with Adam in transformer training to avoid early divergence.

### How many warm‑up steps are typical?  
A rule of thumb is **0.5–5 % of the total training steps**. For example, training a BERT‑size model for 1 M steps often uses **10 k warm‑up steps** (≈1 % of total), which falls within this range. The exact number should be validated on a small hold‑out set.  

---  

*Related concepts*: see [Adam optimiser hyperparameters and their impact](/library/concepts/adam-hyperparameters-impact/), [Early stopping criteria and validation curves](/library/concepts/early-stopping-validation-curves/), and the interview guide [Learning Rate Scheduling Techniques](/library/interview-questions/learning-rate-scheduling-techniques/).
