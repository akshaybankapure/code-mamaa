---
title: Batch‑size selection in stochastic gradient descent
description: Learn how batch size in SGD influences convergence speed, update variance, and memory use, with a concrete code example and interview relevance
track: deep-learning
updated: 2026-12-10
review: passed
---
Batch‑size selection in stochastic gradient descent (SGD) determines how many samples are used to compute each gradient estimate.  
A larger batch reduces the variance of the gradient estimate, potentially speeding convergence but increasing memory usage and reducing the number of weight updates per epoch.  

## Explanation  
In SGD, the update rule is  
`w ← w – η * g_batch`  
where `g_batch = (1/B) Σ_i∈batch ∇L_i(w)` and `B` is the batch size.  
The variance of `g_batch` scales roughly as `σ² / B`, so doubling `B` halves the variance.  
However, the number of parameter updates per epoch is `N / B` (with `N` training samples).  
Thus, a large `B` gives more stable updates but fewer updates per epoch, which can slow progress in terms of wall‑clock time.  
Memory consumption grows linearly with `B` because activations, gradients, and optimizer states must be stored for all samples in the batch.  

## Example  
```python
import torch
from torch import nn, optim

model = nn.Linear(100, 10)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Small batch
batch_small = torch.randn(32, 100)
target_small = torch.randint(0, 10, (32,))
optimizer.zero_grad()          # <‑‑ clear gradients before each backward
loss_small = criterion(model(batch_small), target_small)
loss_small.backward()
optimizer.step()

# Large batch
batch_large = torch.randn(256, 100)
target_large = torch.randint(0, 10, (256,))
optimizer.zero_grad()          # <‑‑ clear gradients before each backward
loss_large = criterion(model(batch_large), target_large)
loss_large.backward()
optimizer.step()
```
With `B=32`, the gradient estimate has higher variance but the update occurs 8× more often per epoch than with `B=256`.  
If GPU memory allows, `B=256` may converge in fewer epochs, but each epoch takes longer and the model may over‑smooth the loss surface.  

## Why it matters in interviews  
Interviewers test understanding of the bias‑variance trade‑off in optimisation, memory constraints, and practical training strategies.  
Candidates should explain how batch size interacts with learning rate schedules, Adam hyperparameters, and techniques like gradient clipping or mixed‑precision training.  

## Related terms  
- **Learning rate schedulers** – adjust `η` during training to compensate for batch‑size effects.  
- **Gradient clipping** – limits gradient norms, often needed with large batches to avoid exploding gradients.  
- **Mixed‑precision training** – reduces memory footprint, enabling larger batches on the same hardware.  
- **Gradient checkpointing** – trades compute for memory, useful when batch size is limited by RAM.  
- **Batch normalization** – normalises activations per batch, its statistics depend on batch size.  
- **Early stopping** – may be triggered earlier when using larger batches due to faster convergence.  

## Frequently asked questions  

### What is the optimal batch size?  
There is no universal optimum; it depends on dataset size, model complexity, GPU memory, and the chosen optimiser.  
A common heuristic is to start with the largest batch that fits in memory and adjust the learning rate accordingly.  

### How does batch size affect Adam?  
Adam maintains per‑parameter first and second moment estimates.  
With very small batches, these estimates become noisy, potentially degrading performance; larger batches provide more stable moment estimates.  

### Can I use a very large batch and still converge?  
Yes, if you scale the learning rate appropriately (e.g., linear scaling rule) and use techniques like warm‑up or gradient clipping, large batches can converge, but they may require more epochs to reach the same generalisation performance.
