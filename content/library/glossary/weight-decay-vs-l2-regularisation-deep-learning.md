---
title: Weight decay vs L2 regularisation in deep learning
description: Learn the precise difference between optimisation‑time weight‑decay and loss‑space L2 penalty, how they appear in PyTorch and TensorFlow, and why this...
track: deep-learning
updated: 2026-12-10
review: passed
---
Weight decay and L2 regularisation both shrink weights, but they act at different stages of optimisation. Weight decay is an optimisation‑time term added to the gradient update, while L2 regularisation is a penalty added to the loss function that is back‑propagated like any other loss component.  
## Explanation  
In a standard optimiser step, weight decay modifies the update rule:  
`w ← w − η (∂L/∂w + λ w)`  
where `λ` is the decay coefficient and `η` the learning rate. The term `λ w` is subtracted from the gradient before the weight is updated, effectively pulling weights toward zero each step.  

L2 regularisation adds a penalty to the loss:  
`L_total = L_data + (λ/2) ||w||^2`  
During back‑propagation the derivative of the penalty is `λ w`, which is added to the gradient of the data loss. The update rule is the same as above, but the penalty is part of the loss rather than a separate optimiser term. In practice, many libraries expose only one interface, but the underlying maths differ.  

Frameworks differ:  
* In PyTorch, `weight_decay` in `optim.SGD` or `optim.Adam` implements optimisation‑time decay.  
* In TensorFlow/Keras, adding `kernel_regularizer=tf.keras.regularizers.l2(λ)` to a layer implements loss‑space L2.  
The two approaches are equivalent if the optimiser uses a fixed learning rate and no adaptive scaling; otherwise they can produce different effective regularisation strengths.  

## Example  
```python
import torch
import torch.nn as nn

# Define a simple scalar variable for the dummy loss
x = torch.tensor([2.0], requires_grad=True)

# Optimiser‑time weight decay
opt = torch.optim.SGD([x], lr=0.1, weight_decay=0.01)
loss = (x - 1)**2  # dummy loss
loss.backward()
opt.step()  # weight becomes 1.798 after one step

# Loss‑space L2 regularisation
layer = nn.Linear(1, 1, bias=False)
layer.weight.data = torch.tensor([[2.0]], requires_grad=True)
x = layer.weight  # reuse the same variable for consistency
loss = (x - 1)**2 + 0.01 * layer.weight.pow(2).sum()
loss.backward()
layer.weight.data -= 0.1 * layer.weight.grad  # manual SGD step
```
Both snippets reduce the weight from 2.0 toward 0, but the decay coefficient and learning‑rate interaction differ.  

## Why it matters in interviews  
Interviewers often ask how to implement weight decay in a specific framework or how it differs from L2 regularisation. A clear answer demonstrates understanding of optimiser internals, the impact of adaptive optimisers, and the subtle differences that affect generalisation.  

## Related terms  
* **L1 regularisation** – penalises absolute weight values, encouraging sparsity.  
* **Adam optimiser hyperparameters** – adaptive learning rates can change the effective strength of weight decay.  
* **Gradient clipping** – prevents exploding gradients, unrelated but often discussed with regularisation.  
* **Early stopping** – another regularisation strategy that monitors validation loss.  
* **Batch normalisation** – normalises activations, can interact with weight decay.  

## Frequently asked questions  
### What happens if I use weight decay with Adam?  
Adam scales gradients by an adaptive factor; weight decay applied directly to the weights is equivalent to L2 regularisation only if the scaling is ignored. Some libraries, like PyTorch, apply decay to the gradient (i.e., `grad += weight_decay * param`) before the Adam update, which can lead to a slightly different regularisation effect.  

### Can I use both weight decay and L2 regularisation together?  
Yes, but it would double‑penalise weights. Typically you choose one approach per optimiser. Mixing them can lead to over‑regularisation unless carefully tuned.  

### Does weight decay affect bias terms?  
In PyTorch, `weight_decay` is applied to all parameters that require gradients unless you explicitly filter them out (e.g., by passing only weight tensors to the optimiser). In Keras, `kernel_regularizer` applies only to weights, while `bias_regularizer` would be needed to regularise biases. Thus, bias regularisation is not automatic and must be specified separately if desired.
