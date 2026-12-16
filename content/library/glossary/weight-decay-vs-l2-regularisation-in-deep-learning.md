---
title: Weight decay versus L2 regularisation in deep learning
description: Understand the mathematical distinction between decoupled weight decay (AdamW) and traditional L2 regularisation, and how each affects optimisation dynamics...
track: llm-genai
updated: 2026-12-15
review: passed
---
Weight decay and L2 regularisation are often conflated, but they differ in how the penalty is applied during optimisation.  
Decoupled weight decay adds a term proportional to the parameter norm directly to the weight update, independent of the gradient, whereas L2 regularisation adds λ w to the gradient (i.e., it is incorporated into the loss).  

## Explanation  
In standard L2 regularisation the loss is augmented:  
`L_total = L_data + λ/2 * ||w||^2`  
During gradient descent the update becomes  
`w ← w - η * (∇L_data + λ * w)`  
The regularisation term scales with the learning rate `η`, so its effect varies with the step size.  

Decoupled weight decay (AdamW) separates the penalty from the gradient:  
`w ← w - η * ∇L_data`  
`w ← w * (1 - η * λ)`  
The decay factor `1 - η * λ` is applied after the gradient step, making the regularisation independent of the gradient scaling (but still proportional to `η`).  

## Example  
```python
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 1)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, weight_decay=0.01)  # L2 regularisation

# Decoupled weight decay
optimizer_wd = optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.01)

x = torch.randn(5, 10)
y = torch.randn(5, 1)

# L2 step
optimizer.zero_grad()
loss = criterion(model(x), y)
loss.backward()
optimizer.step()          # includes λ * w in the gradient

# AdamW step
optimizer_wd.zero_grad()
loss = criterion(model(x), y)
loss.backward()
optimizer_wd.step()       # applies decay after the gradient step
```
With the same `λ` and `η`, AdamW keeps the decay consistent across learning‑rate schedules, whereas SGD with L2 regularisation will shrink weights more aggressively when `η` is large.  

## Why it matters in interviews  
Interviewers often ask candidates to explain how weight decay differs from L2 regularisation because the choice affects convergence and generalisation.  
Understanding the decoupling clarifies why AdamW is preferred in large‑scale transformer training and how it interacts with learning‑rate warm‑ups.  

## Related terms  
- **Gradient clipping** – limits gradient magnitude to prevent exploding gradients.  
- **Weight decay** – the decoupled penalty applied after the gradient step.  
- **L2 regularisation** – penalty added to the loss, scaling with the learning rate.  
- **AdamW optimiser** – Adam variant that implements decoupled weight decay.  
- **Learning‑rate schedule** – strategy for varying `η` during training.  

## Frequently asked questions  
### What happens if I use weight decay with Adam instead of AdamW?  
Adam does not include an implicit L2 term; adding weight decay will add an extra penalty, which can lead to under‑fitting if not tuned properly.  

### Can I use L2 regularisation with AdamW?  
Yes, but it is redundant; AdamW already implements weight decay. Adding L2 will again double‑penalise.  

### Why does AdamW perform better on transformers?  
Because transformers use large batch sizes and learning‑rate warm‑ups, decoupled decay keeps weight regularisation stable across varying `η`, improving convergence and generalisation.
