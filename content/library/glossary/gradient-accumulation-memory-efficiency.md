---
title: Gradient accumulation for memory‑efficient training
description: Learn how gradient accumulation lets you train with large effective batch sizes on limited GPU memory, and why interviewers ask about it
track: mlops
updated: 2026-12-13
review: passed
---
Gradient accumulation is a training trick that simulates a larger batch size by summing gradients over several smaller mini‑batches before applying an optimizer step.  
## Explanation  
In standard training, an optimizer step occurs after each mini‑batch: `θ ← θ – η * ∇L(θ)` where `η` is the learning rate. With gradient accumulation, the model processes `k` mini‑batches of size `b`, accumulates `∑_{i=1}^k ∇L_i(θ)`, then updates once: `θ ← θ – η * (1/k) * ∑_{i=1}^k ∇L_i(θ)`. The effective batch size is `k * b`, but memory usage stays at `b`.  
The technique preserves the statistical properties of large‑batch training (e.g. smoother gradients) while keeping GPU memory consumption low. It is especially useful when the desired batch size exceeds the hardware limit.  
## Example  
```python
import torch
model = torch.nn.Linear(10, 1).cuda()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
accum_steps = 4          # simulate batch size 4x
for i, (x, y) in enumerate(dataloader):
    x, y = x.cuda(), y.cuda()
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss = loss / accum_steps          # average loss over accumulation steps
    loss.backward()
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```
If each mini‑batch contains 32 samples, the effective batch size is 128.  
## Why it matters in interviews  
Interviewers ask about gradient accumulation to gauge a candidate’s understanding of memory‑efficient training, optimizer behaviour, and how to balance batch size with learning dynamics. It also tests knowledge of practical deployment constraints and how to tune hyperparameters when the effective batch size changes.  
## Related terms  
- **Mixed‑precision training** – uses lower‑precision arithmetic to reduce memory and speed up computation.  
- **Gradient checkpointing** – trades compute for memory by recomputing activations during back‑propagation.  
- **Distributed data‑parallelism** – splits a large batch across multiple GPUs and synchronises gradients.  
- **Learning rate scaling** – adjusting the learning rate proportionally to batch size.  
- **Micro‑batching** – processing a single batch in smaller chunks to fit memory.  
- **Batch normalisation** – normalises activations using batch statistics, sensitive to batch size.  
## Frequently asked questions  
### How does gradient accumulation affect learning rate schedules?  
When gradients are averaged over `k` mini‑batches, the effective learning rate per sample remains `η`. If you choose not to average the gradients, you must scale the learning rate down by a factor of `k` (i.e., use `η / k`) to keep the update magnitude the same.  
### Can gradient accumulation be combined with mixed‑precision training?  
Yes. Mixed‑precision reduces memory per mini‑batch, allowing larger `k` or larger base batch sizes. Care must be taken with loss scaling to avoid underflow.  
### Does gradient accumulation change the convergence speed?  
The number of optimizer steps reduces by a factor of `k`, but each step processes more data. Convergence in terms of epochs is similar, though wall‑clock time may increase due to extra forward passes.
