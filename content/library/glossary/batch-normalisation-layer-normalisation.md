---
title: Batch normalisation vs layer normalisation
description: Learn the differences between batch and layer normalisation, when to use each, and see a concise PyTorch implementation.
track: deep-learning
updated: 2026-12-11
review: passed
---
Batch normalisation normalises activations across the batch dimension, stabilising training for feed‑forward and convolutional networks. Layer normalisation normalises across the feature dimension, making it suitable for recurrent or transformer models where batch statistics are unreliable.  

## Explanation  
Batch normalisation computes mean and variance per channel over all samples in a mini‑batch:  

```python
μ = mean(x, dim=0)  
σ² = var(x, dim=0)  
```  

The normalised output is `y = (x - μ) / sqrt(σ² + ε)`. During training, running estimates of μ and σ² are maintained for inference. This reduces internal covariate shift and allows higher learning rates.  

Layer normalisation, in contrast, aggregates statistics over the feature dimension for each sample independently:  

```python
μ_i = mean(x_i, dim=1)  
σ²_i = var(x_i, dim=1)  
y_i = (x_i - μ_i) / sqrt(σ²_i + ε)  
```  
Because it does not depend on batch size, it is robust in small‑batch or online settings and works well in RNNs and transformers where hidden states are correlated across time steps.  

## Example  
```python
import torch
import torch.nn as nn

x = torch.randn(4, 3)  # batch=4, channels=3

bn = nn.BatchNorm1d(3)
ln = nn.LayerNorm(3)

print("BatchNorm output:", bn(x).shape)
print("LayerNorm output:", ln(x).shape)
```
Both return tensors of shape `(4, 3)`, but `bn` normalises per channel across the batch, while `ln` normalises each sample across its 3 channels.  

## Why it matters in interviews  
Interviewers often ask to explain the axis of normalisation and why layer normalisation is preferred for transformers. Demonstrating a clear understanding of the statistical differences and providing a concise code example shows mastery of practical implementation and the ability to choose the right technique for a given architecture.  

## Related terms  
- **Batch Normalisation** – normalises across batch dimension, improves convergence for CNNs.  
- **Layer Normalisation** – normalises across feature dimension, stable for RNNs/transformers.  
- **Group Normalisation** – splits channels into groups, normalises per group, useful when batch size is very small.  
- **Instance Normalisation** – normalises per sample per channel, common in style transfer.  
- **Weight Normalisation** – reparameterises weights to decouple magnitude from direction.  

### Frequently asked questions  
#### What happens if I use batch normalisation with a batch size of 1?  
Batch statistics become unreliable; the running mean/variance will be based on a single sample, leading to noisy estimates and poor generalisation. Layer normalisation avoids this issue.  

#### Can I combine batch and layer normalisation in the same model?  
Yes, some architectures use batch normalisation in convolutional layers and layer normalisation in transformer blocks. Mixing can be beneficial if the training regime changes (e.g., switching to very small batches).  

#### Does layer normalisation require running statistics?  
No. Layer normalisation computes statistics on‑the‑fly for each sample, so no running mean or variance is stored, simplifying inference.
