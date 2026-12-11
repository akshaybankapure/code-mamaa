---
title: Batch normalization: why it works and when to use it
description: Learn why batch normalization stabilises deep nets, how it rescales activations, its impact on gradients and regularisation, and when to apply it.
track: deep-learning
updated: 2026-12-11
review: flagged
---
Batch normalization (BN) normalises each mini‑batch’s activations to zero mean and unit variance, then restores representational power with learned scale γ and shift β. It speeds up training, mitigates internal covariate shift, and provides a regularising effect that often reduces the need for dropout.

## Intuition

Deep networks suffer from *internal covariate shift*: as parameters change, the distribution of layer inputs shifts, forcing later layers to constantly re‑adapt. BN keeps the distribution of each layer’s inputs stable across training steps. By forcing a consistent mean and variance, the subsequent non‑linearities operate in a regime where their gradients are well‑behaved, reducing both vanishing and exploding gradients. The learned affine parameters let the network recover any required distribution, so BN does not limit expressiveness.

## How it works

For a given layer and mini‑batch **X** of shape *(N, C, …)* (N examples, C channels), BN performs:

1. **Compute batch statistics**  
   `μ_B = 1/(N*H*W) * Σ_{i} x_i`  
   `σ_B^2 = 1/(N*H*W) * Σ_{i} (x_i - μ_B)^2`  

   (For fully‑connected layers the sum is over the batch dimension only.)

2. **Normalise**  
   `x̂_i = (x_i - μ_B) / sqrt(σ_B^2 + ε)`  

   ε≈1e‑5 prevents division by zero.

3. **Scale and shift** (learnable per‑channel parameters)  
   `y_i = γ * x̂_i + β`

During inference, running averages `μ̂` and `σ̂^2` collected during training replace the batch statistics.

### Gradient flow

Let `L` be the loss. The derivative of `L` w.r.t. the pre‑BN activation `x_i` can be expressed as:

`∂L/∂x_i = (1/√(σ_B^2+ε)) * (∂L/∂x̂_i - (1/m) Σ_j ∂L/∂x̂_j - x̂_i * (1/m) Σ_j ∂L/∂x̂_j * x̂_j)`

where *m* is the number of elements normalised together. The term `1/√(σ_B^2+ε)` rescales the gradient, preventing it from shrinking when activations are large. The subtraction of the mean of the gradients enforces zero‑mean gradient updates, which stabilises optimisation.

### Regularisation effect

Because the statistics are computed on a random mini‑batch, each forward pass injects noise into the normalised activations. This stochasticity acts similarly to dropout: it discourages co‑adaptation of neurons and improves generalisation. Empirically, models with BN often achieve comparable test error with lower dropout rates.

## Worked example

```python
import torch, torch.nn as nn

# Simple linear layer with BN
layer = nn.Sequential(
    nn.Linear(4, 4, bias=False),
    nn.BatchNorm1d(4, eps=1e-5, momentum=0.1)  # γ and β are learnable
)

# Mini‑batch of 3 examples
x = torch.tensor([[1., 2., 3., 4.],
                  [2., 3., 4., 5.],
                  [0., 1., 0., 1.]], dtype=torch.float32)

y = layer(x)
print('output:', y)
```

Assume the linear weights are the identity matrix. The batch mean is `[1., 2., 2., 3.]` and variance `[0.667, 0.667, 2.667, 2.667]`. After normalisation each feature has zero mean and unit variance; the subsequent scale γ (initialised to 1) and shift β (initialised to 0) leave the distribution unchanged. During training the running averages will converge to the true dataset statistics, and at inference the same normalisation is applied deterministically.

## When to use it and trade‑offs

| Scenario                              | Use BN? | Reasoning / trade‑off |
|--------------------------------------|--------|-----------------------|
| Very deep CNNs (≥50 layers)          | ✅      | Stabilises gradients, enables higher learning rates |
| Small fully‑connected nets (<10 k params) | ⚪️      | Overhead may outweigh benefit; consider weight init instead |
| Recurrent networks (RNN, LSTM)       | ❌      | Temporal dependence breaks i.i.d. batch assumption; LayerNorm is preferred |
| Very small batch size (≤8)           | ⚠️      | Statistics become noisy; use GroupNorm or switch to `BatchNorm` with `track_running_stats=False` |
| Mixed‑precision training             | ✅      | BN’s reduction of activation range improves FP16 stability |
| Deployment on edge devices            | ⚠️      | Extra per‑channel γ,β adds parameters; may fuse BN into preceding conv for inference |

## Common mistakes

* **Using batch statistics at inference** – forgetting to switch the model to `eval()` leaves BN in training mode, causing unpredictable outputs.  
* **Applying BN after a non‑linear activation** – the usual order is *linear → BN → non‑linear*; placing BN after ReLU discards negative information and changes the intended normalisation.  
* **Very small batches without running‑average fallback** – the variance estimate becomes biased; either increase batch size, use `BatchNorm` with `momentum=0`, or switch to GroupNorm.  
* **Omitting ε** – division by zero can occur when a channel’s variance is near zero, leading to NaNs.  
* **Assuming BN eliminates the need for any regularisation** – while BN provides some regularising noise, over‑fitting can still happen, especially on small datasets.

## How interviewers test this

* **Typical question**: “Explain batch normalization and why it helps training deep networks.”  
  *Strong answer*: Define the three steps (statistics, normalisation, affine transform), mention internal covariate shift, describe how BN rescales gradients, and note the regularisation effect.  
* **Follow‑up**: “What changes when batch size is 2?” – discuss noisy estimates, reliance on running averages, and alternatives like GroupNorm.  
* **Code‑write**: “Implement BN forward pass for a fully‑connected layer.” – expect correct computation of mean, variance, normalisation, and use of γ,β.  
* **Design**: “When would you prefer LayerNorm over BatchNorm?” – answer with recurrent models, variable batch sizes, and the per‑sample normalisation property.  
* **Advanced**: “How does BN interact with the learning rate schedule?” – mention that BN allows higher learning rates and often reduces the need for aggressive LR decay, linking to [learning rate schedulers in practice](/library/concepts/learning-rate-schedulers-practice/).

## Frequently asked questions

### How does BN differ from Layer Normalisation?
BN computes statistics across the batch dimension, while LayerNorm computes them across the feature dimension of each sample. Consequently BN is sensitive to batch size, whereas LayerNorm works with any batch size and is common in Transformers.

### Can BN be used with dropout?
Yes, but the order matters: the usual pattern is `Linear → BN → ReLU → Dropout`. BN’s stochasticity reduces the need for high dropout rates, so you may lower the dropout probability.

### Why does BN enable larger learning rates?
Normalising activations keeps their scale roughly constant, preventing large updates from causing exploding activations. This stabilises optimisation, allowing a higher base learning rate before divergence.

### What is the purpose of the ε term?
ε prevents division by zero when a channel’s variance is extremely small, ensuring numerical stability and avoiding NaNs in both forward and backward passes.

### Does BN add inference latency?
During inference BN is a simple affine transform (`γ * (x - μ̂) / sqrt(σ̂^2 + ε) + β`). It can be fused into the preceding convolution or linear layer, so the runtime cost is negligible.  

---  

*Related concepts*: [Batch Normalisation vs Layer Normalisation](/library/interview-questions/batch-normalisation-vs-layer-normalisation/), [Weight Initialization Schemes](/library/interview-questions/weight-initialisation-schemes/), [Gradient Vanishing and Exploding Problems](/library/interview-questions/gradient-vanishing-and-exploding-problems/).
