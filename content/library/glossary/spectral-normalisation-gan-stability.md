---
title: Spectral normalisation for GAN stability
description: Learn how spectral normalisation constrains layer weights, stabilises GAN training, and see a concise code example with key interview points.
track: deep-learning
updated: 2026-12-10
review: passed
---
Spectral normalisation is a weight‑scaling technique that limits the spectral norm (largest singular value) of a layer’s weight matrix to one, ensuring the layer’s Lipschitz constant does not exceed one. This constraint reduces gradient magnitudes and prevents the discriminator from becoming too powerful, which in turn stabilises GAN training.  

## Explanation  
Spectral normalisation rescales a weight matrix \(W\) by its spectral norm \(\sigma(W)\):  
\(W_{\text{SN}} = W / \sigma(W)\).  
The spectral norm is the largest singular value of \(W\), obtainable via power iteration. By enforcing \(\sigma(W_{\text{SN}})=1\), each layer becomes 1‑Lipschitz, limiting how much the output can change for a unit change in input.  

In a GAN, the discriminator’s gradients drive the generator. If the discriminator grows too quickly, its gradients explode, causing the generator to collapse. Spectral normalisation keeps the discriminator’s gradients bounded, allowing the generator to learn steadily. It is often combined with other stabilisers such as gradient penalty or label smoothing.  

## Example  
```python
import torch
import torch.nn as nn

class SNLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        # u is a buffer that is updated during power iteration
        self.register_buffer('u', torch.randn(1, out_features))
        # initialise u to unit norm
        self.u = self.u / self.u.norm(dim=1, keepdim=True)

    def forward(self, x):
        # power iteration (1 step)
        v = torch.nn.functional.normalize(torch.matmul(self.u, self.weight), dim=1)
        sigma = torch.matmul(torch.matmul(self.u, self.weight), v.t()).squeeze()
        # update u for the next iteration
        self.u = torch.nn.functional.normalize(torch.matmul(v, self.weight.t()), dim=1)
        w_sn = self.weight / sigma
        return nn.functional.linear(x, w_sn, self.bias)

# Simple discriminator layer
disc = SNLinear(128, 1)
x = torch.randn(16, 128)
out = disc(x)   # output with spectral norm 1
```
Running the power iteration once per batch keeps the spectral norm close to one without significant overhead.  

## Why it matters in interviews  
Interviewers will ask how to stabilise GANs and expect you to mention spectral normalisation as a lightweight, per‑layer constraint. Understanding the link between spectral norm and Lipschitz continuity demonstrates depth in both linear algebra and adversarial training dynamics. Be prepared to explain why a 1‑Lipschitz discriminator is beneficial and how it compares to gradient penalty methods.  

## Related terms  
- **Gradient penalty** – adds a penalty term \((\|\nabla_x D(x)\|_2 - 1)^2\) to enforce 1‑Lipschitzness.  
- **Weight clipping** – hard‑clipping weights to a fixed range, a crude Lipschitz enforcement.  
- **Batch normalisation** – normalises activations per batch, unrelated to weight scaling but often used alongside.  
- **Spectral normalisation** – scales weights by their largest singular value.  
- **Lipschitz continuity** – function bound on output change per unit input change.  

## Frequently asked questions  

### What is the computational cost of spectral normalisation?  
A single power‑iteration step per forward pass adds a few matrix multiplications, negligible compared to a full back‑prop pass.  

### Does spectral normalisation replace gradient penalty?  
Not necessarily; it is a lighter alternative. Some models combine both for stronger stability.  

### Can spectral normalisation be applied to convolutional layers?  
Yes, by reshaping the convolution kernel into a matrix or applying the technique directly to the filter tensor.
