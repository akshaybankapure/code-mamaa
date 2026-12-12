---
title: Learning rate range test for optimal LR
description: Learn how to run a learning‑rate range test, interpret loss curves, and choose a good starting learning rate for training deep nets.
track: deep-learning
updated: 2026-12-11
review: passed
---
A learning‑rate range test is a quick experiment that runs a model for a few epochs while steadily increasing the learning rate from a very small value to a large one. The test records the training loss at each step, producing a curve that shows where the loss starts to diverge, allowing the practitioner to pick a learning rate that is high enough for fast convergence but low enough to avoid instability.  

## Explanation  
The test uses a schedule  
`lr_t = lr_start * (lr_end / lr_start)^(t / T)`  
where `t` is the current step and `T` is the total number of steps. The loss is plotted against `log10(lr_t)`. A steep downward slope indicates useful learning; a sudden upward jump signals that the learning rate is too high. The optimal starting learning rate is typically chosen a few orders of magnitude below the point where loss begins to rise sharply, often at the “knee” of the curve.  

Choosing this value is critical because it controls the step size in gradient descent. Too low a rate leads to slow training; too high a rate causes oscillations or divergence. The range test is agnostic to the optimiser, but it is most useful with adaptive optimisers such as Adam, where the effective step size is already scaled by per‑parameter moments.  

## Example  
```python
import torch, math
from torch import nn, optim

model = nn.Linear(10, 1)
optimizer = optim.SGD(model.parameters(), lr=1e-7)
criterion = nn.MSELoss()

lr_start, lr_end = 1e-7, 1e-1
steps = 1000
for step in range(steps):
    lr = lr_start * (lr_end / lr_start) ** (step / steps)
    for p in model.parameters():
        p.data.add_(torch.randn_like(p.data) * lr)  # dummy update
    loss = criterion(torch.randn(32,10), torch.randn(32,1))
    print(step, math.log10(lr), loss.item())
```
Plotting `loss` vs `log10(lr)` will typically show a decreasing trend up to a certain LR, after which loss may increase or plateau; the exact point depends on the model and data. A good starting LR might be `1e-4` or `1e-5`, but this depends on the specific problem.  

## Why it matters in interviews  
Interviewers expect candidates to demonstrate practical knowledge of hyper‑parameter tuning. Explaining the range test shows understanding of learning‑rate dynamics, the ability to interpret diagnostic plots, and how to translate that into a concrete training schedule. It also signals familiarity with optimisation theory and the trade‑offs between speed and stability.  

## Related terms  
- **Learning‑rate scheduler** – a predefined schedule applied after training starts.  
- **Warm‑up** – a short phase where the LR increases from zero to the target value.  
- **Cyclical learning rates** – oscillating LR between two bounds during training.  
- **Gradient clipping** – limiting gradient norms to prevent exploding gradients.  
- **Early stopping** – halting training when validation loss stops improving.  

### Frequently asked questions  
#### What if the loss curve is flat for most of the range?  
A flat curve suggests the model is not learning, possibly due to poor initialization, wrong loss function, or insufficient data. In such cases, revisit the model architecture or data preprocessing before tuning the LR.  

#### Can I use the range test with Adam?  
Yes. The test works with any optimiser; the LR values are interpreted relative to the optimiser’s internal scaling. For Adam, the effective step size is smaller, so the “knee” may appear at a higher LR compared to SGD.  

#### How many steps are enough for a reliable test?  
A few hundred to a thousand steps usually suffice. The goal is to capture the transition from decreasing to increasing loss, not to train the model fully.
