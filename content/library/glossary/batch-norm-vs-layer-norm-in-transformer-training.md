---
title: Batch‑norm vs Layer‑norm in Transformer Training
description: Learn how batch‑norm and layer‑norm stabilize transformer training, their mathematical differences, and why interviewers probe their trade‑offs
track: deep-learning
updated: 2026-12-15
review: passed
---
Batch‑norm and layer‑norm are two normalisation schemes that rescale activations to improve optimisation stability. Batch‑norm normalises across the mini‑batch dimension, while layer‑norm normalises across the feature dimension for each sample.  

## Explanation  
Batch‑norm computes mean and variance over the batch:  
`μ_b = mean(x_b)` and `σ_b^2 = var(x_b)` for each feature, then `x̂ = (x - μ_b) / sqrt(σ_b^2 + ε)` and scales with learnable `γ, β`. It relies on sufficiently large, independent batches to estimate statistics accurately.  

Layer‑norm, in contrast, aggregates over the hidden units of a single token:  
`μ_l = mean(x_l)` and `σ_l^2 = var(x_l)` for each sample, then `x̂ = (x - μ_l) / sqrt(σ_l^2 + ε)` with its own `γ, β`. It is independent of batch size and works well in sequence models where batch statistics are noisy.  

## Example  
```python
import torch
x = torch.randn(4, 10)  # batch 4, feature 10
# Batch‑norm
bn = torch.nn.BatchNorm1d(10)
y_bn = bn(x)
# Layer‑norm
ln = torch.nn.LayerNorm(10)
y_ln = ln(x)
```
With a batch size of 4, batch‑norm estimates are less reliable than layer‑norm’s per‑sample normalisation.  

## Why it matters in interviews  
Interviewers ask about these techniques to gauge a candidate’s understanding of optimisation dynamics in deep models. Knowing when batch‑norm fails (small batches, sequence data) and why layer‑norm is preferred in transformers demonstrates depth in practical training decisions.  

## Related terms  
- **Batch Normalisation** – normalises across batch dimension, reduces internal covariate shift.  
- **Layer Normalisation** – normalises across features per sample, batch‑size agnostic.  
- **Weight Normalisation** – reparameterises weights to decouple magnitude and direction.  
- **Residual Connections** – help gradient flow, often paired with normalisation.  
- **Adam Optimiser** – adaptive learning rates, sensitive to normalisation choice.  

## Frequently asked questions  
### Why is layer‑norm preferred in transformers over batch‑norm?  
Because transformer inputs are sequences where batch statistics vary per token; layer‑norm provides stable per‑token scaling regardless of batch size, avoiding the need for large batches.  

### Can batch‑norm be used in transformer training?  
It can be used, but it requires careful batch‑size selection and often a running‑average of statistics during inference, which adds complexity.  

### Does normalisation affect model capacity?  
Normalisation does not change parameter count but can implicitly regularise by constraining activation distributions, often improving generalisation.
