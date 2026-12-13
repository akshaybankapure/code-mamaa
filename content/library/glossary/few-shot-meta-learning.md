---
title: Few‑shot learning with meta‑learning algorithms
description: Learn how MAML and Reptile enable few‑shot learning, their mathematical formulation, practical code, and why they are key interview topics for ML engineers.
track: mlops
updated: 2026-12-13
review: flagged
---
Few‑shot learning with meta‑learning algorithms refers to training a model that can adapt to new tasks using only a handful of examples. Meta‑learning methods such as Model‑Agnostic Meta‑Learning (MAML) and Reptile learn a good initialisation that can be fine‑tuned quickly on new data.  

## Explanation  
MAML optimises an initial parameter vector `theta` so that a single gradient step on a small support set yields low loss on a query set. The meta‑objective is  
`min_theta E_T [ L_T(theta - alpha * grad_theta L_T(theta)) ]`  
where `T` indexes tasks, `alpha` is the inner‑loop learning rate, and `L_T` is the task loss.  
Reptile is a first‑order approximation that avoids computing second‑order gradients. It repeatedly samples a task, performs several SGD steps to obtain `theta'`, then updates the meta‑parameter:  
`theta <- theta + beta * (theta' - theta)`  
with `beta` the meta‑learning rate. Both algorithms produce a shared starting point that generalises across tasks.  

## Example  
Suppose we have 5 image classification tasks, each with 5 training examples (5‑shot).  
```python
import torch
from torch import nn, optim

# Simple CNN
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
theta = list(model.parameters())

# Inner loop
inner_lr = 0.01
task_loss = nn.CrossEntropyLoss()
support_loader = ...  # 5 examples
query_loader = ...    # 15 examples

# MAML update
for _ in range(5):  # inner steps
    loss = task_loss(model(support_loader[0]), support_loader[1])
    grads = torch.autograd.grad(loss, theta, create_graph=True)
    theta = [p - inner_lr * g for p, g in zip(theta, grads)]

# Meta‑gradient
meta_loss = task_loss(model(query_loader[0]), query_loader[1])
meta_grads = torch.autograd.grad(meta_loss, theta)
# Apply meta‑update with outer_lr
outer_lr = 0.001
theta = [p - outer_lr * g for p, g in zip(theta, meta_grads)]
```
After training on many such tasks, a new task with only 5 examples can be fine‑tuned in a single step to achieve competitive accuracy.  

## Why it matters in interviews  
Interviewers focus on MAML and Reptile to assess understanding of gradient‑based meta‑learning, optimisation nuances, and the trade‑off between inner‑ and outer‑loop learning rates. Demonstrating how to implement the algorithms and discuss their computational costs shows depth in algorithmic design and practical deployment considerations.  

## Related terms  
- **Transfer learning** – fine‑tuning a pre‑trained model on a new task.  
- **Few‑shot classification** – predicting labels from very few labeled examples.  
- **Meta‑training vs meta‑testing** – training the meta‑learner across tasks versus evaluating on unseen tasks.  
- **First‑order MAML (FOMAML)** – MAML variant that ignores second‑order terms for efficiency.  
- **Reptile vs MAML** – Reptile uses a simple weighted average update, MAML uses explicit gradient steps.  

## Frequently asked questions  
### What is the main difference between MAML and Reptile?  
MAML optimises a meta‑objective that requires second‑order gradients; Reptile approximates this with a first‑order update that is cheaper but may converge slower.  

### How does few‑shot learning relate to transfer learning?  
Few‑shot learning can be seen as a form of transfer learning where the source tasks are many small tasks and the target task has very few examples; meta‑learning learns a transferable initialization.  

### Can MAML be applied to reinforcement learning?  
Yes, MAML has been extended to RL by treating each task as a different environment and using policy gradients as the inner‑loop updates.
