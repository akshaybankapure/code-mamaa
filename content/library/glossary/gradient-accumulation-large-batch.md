---
title: Gradient accumulation for large‑batch training
description: Learn how gradient accumulation lets you train with a larger effective batch size than GPU memory allows, with formulas, code, and interview relevance
track: deep-learning
updated: 2026-12-10
review: passed
---
Gradient accumulation is a technique that simulates a large batch by summing gradients over several smaller forward‑backward passes before applying an optimiser step. The effective batch size equals the product of the per‑pass batch size and the number of accumulation steps.  

## Explanation  
During training, the loss for a mini‑batch `B` is computed as `L = (1/|B|) Σ_i loss_i`. In gradient accumulation, we perform `K` such mini‑batches, accumulating gradients `g = Σ_k ∇L_k`. After `K` passes, the optimiser updates parameters using `θ ← θ - η * (g / K)`. This is equivalent to a single forward‑backward pass with batch size `K * |B|`, but the memory footprint remains that of a single mini‑batch.  

The key is that gradients are stored in floating‑point buffers that can be larger than activations, allowing the effective batch to exceed GPU memory limits. Accumulation can be combined with mixed‑precision or gradient checkpointing for further savings.  

## Example  
Suppose a model requires 128 GB of memory for a batch of 256 images. With a 16 GB GPU, we can process 32 images at a time. By accumulating over `K = 8` passes, the effective batch size becomes `32 * 8 = 256`.  

```python
import torch.nn as nn

optimizer.zero_grad()
accum_steps = 8
criterion = nn.CrossEntropyLoss()  # or any appropriate loss
for i, (x, y) in enumerate(dataloader):
    loss = criterion(model(x), y) / accum_steps
    loss.backward()
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

Here the loss is divided by `accum_steps` so that the summed gradient matches the true batch‑size gradient.  

## Why it matters in interviews  
Interviewers test your ability to optimise training pipelines under hardware constraints. Demonstrating knowledge of gradient accumulation shows you can scale models, manage memory, and understand the trade‑off between wall‑time and batch statistics. It also indicates familiarity with advanced optimisation techniques like mixed‑precision or checkpointing.  

## Related terms  
- **Gradient checkpointing** – trade compute for memory by recomputing activations during backprop.  
- **Mixed‑precision training** – use 16‑bit floats to reduce memory and increase throughput.  
- **Effective batch size** – total number of samples processed before an optimiser step.  
- **Learning rate scaling** – adjust `η` proportionally to effective batch size.  
- **Batch norm statistics** – running mean/variance depend on effective batch size.  

### Frequently asked questions  
#### How does gradient accumulation affect learning rate?  
When increasing the effective batch size, it is common to scale the learning rate proportionally (e.g., `η_new = η_old * K`). This keeps the step size in parameter space comparable to the original schedule.  

#### Can I combine accumulation with Adam?  
Yes. Accumulate gradients normally, then call `optimizer.step()` once per `K` mini‑batches. Adam’s internal moment estimates are updated only at the step, so the behaviour matches a single large batch.  

#### Does accumulation change the variance of the gradient estimate?  
Accumulation reduces variance compared to a single small batch because it averages over `K` independent gradients. However, the variance is still higher than that of a true large batch if the mini‑batches are not perfectly independent.
