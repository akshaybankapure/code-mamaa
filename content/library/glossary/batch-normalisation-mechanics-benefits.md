---
title: Batch normalisation mechanics and benefits
description: Discover how batch normalisation normalises activations, tracks running statistics with momentum, and why it is a key topic in deep‑learning interviews
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Batch normalisation (BN) normalises each feature of a layer’s input to zero mean and unit variance over a mini‑batch, then rescales and shifts the result with learnable parameters γ and β.  

## Explanation  

For a mini‑batch of size *m*, BN computes the per‑feature mean μ̂ and variance σ̂²:  

μ̂ = 1/*m* Σᵢ xᵢ, σ̂² = 1/*m* Σᵢ (xᵢ – μ̂)².  

The normalised activation is  

x̂ = (x – μ̂) / √(σ̂² + ε).  

γ and β are learnable parameters that are updated during back‑propagation.  

During training the running estimates of the mean and variance are updated with a momentum parameter *p* (0 < *p* ≤ 1) as:  

running_mean ← (1 – *p*) · running_mean + *p* · μ̂,  

running_var  ← (1 – *p*) · running_var + *p* · σ̂².  

During inference the stored running_mean and running_var are used directly.  

The small constant ε prevents division by zero and controls numerical stability.  

## Example  

```python
import torch, torch.nn as nn
bn = nn.BatchNorm1d(3, momentum=0.9)
x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.float)
out = bn(x)
print(out)                 # normalised output
print(bn.running_mean)     # running mean after forward
print(bn.running_var)      # running variance after forward
```  

With the two‑sample batch, μ̂ = [2.5, 3.5, 4.5] and σ̂² = [2.25, 2.25, 2.25].  
After the forward pass, running_mean ≈ 0.9 × 2.5 = 2.25 and running_var ≈ 0.9 × 2.25 = 2.025.  

## Why it matters in interviews  

Interviewers probe BN’s ability to reduce internal covariate shift, its effect on gradient flow, and the role of momentum and ε in maintaining stable running statistics. Candidates should explain how BN allows higher learning rates and faster convergence, and why it is often paired with other regularisers such as weight decay.  

## Related terms  

- **Layer Normalisation** – normalises across features within a single sample, independent of batch size.  
- **Group Normalisation** – splits channels into groups and normalises each group, useful when batch size is small.  
- **Weight Normalisation** – reparameterises weight vectors to decouple magnitude from direction, improving optimisation.  
- **Dropout** – randomly zeroes activations to prevent co‑adaptation of neurons.  
- **Gradient clipping** – limits gradient norms to avoid exploding gradients.  
- **Batch‑size effects** – small batches produce noisy estimates of μ̂ and σ̂², affecting training stability.  

## Frequently asked questions  

### What happens if ε is set too high?  

A large ε reduces the influence of variance scaling, making the normalisation less effective and potentially slowing convergence.  

### Can BN be used with recurrent networks?  

Standard BN is unsuitable for RNNs because the time‑dependent inputs violate the assumption of independent samples; alternatives like LayerNorm or BatchNorm over time steps are preferred.  

### Does BN replace the need for weight decay?  

No. BN stabilises activations but does not regularise weights; weight decay or L2 regularisation is still recommended.
