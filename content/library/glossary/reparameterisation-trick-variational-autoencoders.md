---
title: Reparameterisation trick in variational autoencoders
description: Learn how the reparameterisation trick enables back‑propagation through stochastic nodes in VAEs, with a concise PyTorch example and interview relevance
track: deep-learning
updated: 2026-12-10
review: passed
---
Reparameterisation trick turns a stochastic sampling operation into a deterministic function of a noise variable, allowing gradients to flow through the sampling step. In a variational autoencoder (VAE), the encoder outputs mean μ and log‑variance logσ² for a latent variable z; the trick rewrites z = μ + σ ⊙ ε, where ε ~ N(0, I) and σ = exp(0.5 · logσ²).  

## Explanation  
The key idea is to separate the randomness (ε) from the parameters (μ, σ). The loss, typically the evidence lower bound (ELBO), depends on z, so we need ∂L/∂μ and ∂L/∂σ. By expressing z deterministically as a function of μ, σ, and ε, standard automatic differentiation can compute these gradients. The reparameterisation reduces variance compared to score‑function estimators and is essential for efficient VAE training.  

## Example  
```python
import torch
from torch import nn

class Encoder(nn.Module):
    def __init__(self, in_dim, z_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, 2*z_dim)  # outputs [mu, logvar]

    def forward(self, x):
        h = self.fc(x)
        mu, logvar = h.chunk(2, dim=-1)
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps          # reparameterisation
        return z, mu, logvar

# Dummy data
x = torch.randn(4, 10)          # batch of 4, 10 features
enc = Encoder(10, 3)
z, mu, logvar = enc(x)

print(z.shape)  # torch.Size([4, 3])
```
The gradients of any downstream loss with respect to μ and logσ² are computed automatically.  

## Why it matters in interviews  
Interviewers often ask how to train models with stochastic nodes. Demonstrating the reparameterisation trick shows mastery of variational inference and back‑propagation. It also highlights awareness of variance reduction techniques and the practical use of PyTorch’s autograd.  

## Related terms  
- **Variational inference** – approximating intractable posteriors with tractable families.  
- **ELBO (Evidence Lower Bound)** – objective maximised in VAEs.  
- **Score‑function estimator** – alternative gradient estimator with higher variance.  
- **KL divergence** – regulariser term in VAE loss.  
- **Latent variable model** – generative model with hidden variables.  

## Frequently asked questions  
### What if the latent distribution is not Gaussian?  
The reparameterisation trick can be adapted to other distributions that admit a differentiable transformation, e.g. using the Gumbel‑Softmax for discrete variables.  

### How does this relate to dropout as a Bayesian approximation?  
Dropout can be viewed as sampling from a Bernoulli mask; however, gradients flow through the network without reparameterising the Bernoulli mask because the mask is treated as a constant during each forward pass. Reparameterisation is not typically applied to dropout.  

### Why is variance reduction important?  
High‑variance gradient estimates slow convergence and can lead to unstable training; the reparameterisation trick provides a low‑variance, unbiased estimator that is practical for deep networks.
