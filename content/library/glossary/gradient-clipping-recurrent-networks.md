---
title: Gradient clipping in recurrent networks
description: Discover how gradient clipping stabilises recurrent networks, the two main clipping strategies, and see a concise PyTorch example.
track: deep-learning
updated: 2026-12-10
review: passed
---
Gradient clipping limits the magnitude of gradients during back‑propagation to prevent exploding gradients in recurrent neural networks. By rescaling gradients that exceed a threshold, it keeps training numerically stable and allows deeper or longer‑sequence models to learn.  

## Explanation  
Recurrent networks propagate errors through many time steps. If a gradient grows multiplicatively, it can explode, causing numerical overflow and loss divergence. Gradient clipping caps the norm or individual values of the gradient vector before the optimiser step.  

Two common strategies:  
*Norm clipping*: if `||g|| > clip_value`, set `g = g * (clip_value / ||g||)`.  
*Value clipping*: replace each component `g_i` with `clip_value * sign(g_i)` if `|g_i| > clip_value`.  

Norm clipping preserves the overall direction of the gradient while bounding its magnitude, which is useful when the gradient direction matters for convergence. Value clipping is simpler to implement and can be effective when gradients are sparse or when a hard cap on each component is desired. Both techniques are agnostic to the optimiser and can be combined with other regularisers such as weight decay or dropout.  

## Example  
```python
import torch
from torch import nn

# Simple RNN for illustration
rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True)
optimizer = torch.optim.Adam(rnn.parameters(), lr=1e-3)

# Dummy data: batch of 32 sequences, each 5 time steps, 10 features
x = torch.randn(32, 5, 10)
h0 = torch.zeros(1, 32, 20)

output, h = rnn(x, h0)
loss = output.sum()          # arbitrary scalar loss
loss.backward()

# Apply norm clipping with a maximum norm of 5.0
torch.nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=5.0)

optimizer.step()
optimizer.zero_grad()
```

If you prefer value clipping, replace the clipping line with:
```python
for p in rnn.parameters():
    if p.grad is not None:
        p.grad.data.clamp_(-5.0, 5.0)
```

## Why it matters in interviews  
Interviewers often ask how you would handle exploding gradients in RNNs. Demonstrating knowledge of both norm and value clipping, explaining the intuition behind each, and providing a runnable PyTorch snippet shows practical competence. It also signals awareness of how clipping interacts with optimisers and other regularisation techniques.  

## Related terms  
- **Exploding gradients** – rapid growth of gradient norms that destabilises training.  
- **Vanishing gradients** – gradients shrink to zero, preventing learning in early layers.  
- **Weight decay** – L2 regularisation applied to weights during optimisation.  
- **Gradient clipping for RNNs** – specific techniques tailored to recurrent architectures.  
- **Learning rate schedulers** – adjust step size to aid convergence.  
- **Batch normalisation** – normalises activations to reduce internal covariate shift.  

## Frequently asked questions  
### What happens if I clip too aggressively?  
Over‑clipping forces gradients to be very small, slowing convergence and potentially causing the optimiser to get stuck in flat regions.  

### Can I combine clipping with other regularisers?  
Yes. Clipping is orthogonal to weight decay, dropout, or batch normalisation; it only bounds gradients before the optimiser step.  

### Is clipping necessary with Adam?  
Adam includes adaptive scaling that mitigates large updates, but in very deep RNNs or long sequences clipping can still be beneficial for numerical stability.
