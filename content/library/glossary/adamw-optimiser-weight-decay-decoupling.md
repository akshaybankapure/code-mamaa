---
title: AdamW optimiser and weight decay decoupling
description: Learn how AdamW decouples weight decay from adaptive learning rates, its mathematical basis, PyTorch usage, and interview relevance
track: deep-learning
updated: 2026-12-10
review: passed
---
AdamW is an optimiser that applies weight decay as a separate L2 penalty term, independent of the adaptive learning rate updates of Adam.  
It prevents the implicit scaling of weight decay by the adaptive step sizes that occur in the original Adam optimiser.  

## Explanation  
In Adam, the weight update for a parameter `w` is  
`w ← w - η * (m̂ / (sqrt(v̂) + ε))`  
where `m̂` and `v̂` are bias‑corrected first and second moment estimates.  
Adding L2 regularisation to the loss, as in Adam, effectively multiplies the decay term by `1 / (sqrt(v̂) + ε)`, making the decay rate vary with the parameter’s historical gradients.  
AdamW separates the two operations: first apply Adam’s adaptive update, then subtract a fixed fraction of the weight, scaled by the learning rate:  
`w ← w - lr * (m̂ / (sqrt(v̂) + ε))`  
`w ← w - lr * λ * w`  
where `λ` is the weight‑decay coefficient.  

This decoupling ensures that weight decay behaves like classic L2 regularisation, independent of the adaptive learning dynamics, leading to more predictable regularisation effects.  

## Example  
```python
import torch
import torch.nn as nn
from torch.optim import AdamW

model = nn.Linear(10, 2)
optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

x = torch.randn(4, 10)
y = torch.randint(0, 2, (4,))

criterion = nn.CrossEntropyLoss()
for _ in range(5):
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
```
Here `weight_decay=1e-2` applies a constant 0.01 penalty to all weights after each Adam update, regardless of the adaptive step size.  

## Why it matters in interviews  
Interviewers often ask about the difference between weight decay and L2 regularisation in Adam.  
Demonstrating knowledge of AdamW shows awareness of practical optimisation pitfalls and recent research trends.  
It also signals familiarity with PyTorch’s optimiser API and the ability to implement custom training loops.  

## Related terms  
- **Adam optimiser hyperparameters and their impact** – how β₁, β₂, ε influence adaptive updates.  
- **Weight decay vs L2 regularisation in optimisers** – conceptual distinction and implementation differences.  
- **Learning rate schedulers in practice** – adjusting η over time to complement weight decay.  
- **Gradient clipping techniques for RNNs** – stabilising updates in recurrent architectures.  
- **Batch normalization: why it works and when to use it** – another regularisation strategy.  

## Frequently asked questions  

### What is the practical effect of decoupling weight decay?  
It removes the dependency of the decay term on the adaptive learning rate, yielding a consistent regularisation strength across all parameters and improving generalisation, especially in large‑scale models.  

### Can I use weight decay with other optimisers like SGD?  
Yes. SGD with weight decay applies the same decoupled update: `w -= lr * grad` followed by `w -= lr * λ * w`. The effect is identical to AdamW’s decoupled step.  

### Is AdamW equivalent to adding an L2 penalty to the loss?  
No. Adding L2 to the loss in Adam implicitly scales the penalty by the adaptive denominator, whereas AdamW applies a fixed decay after the update, matching the behaviour of classical L2 regularisation.
