---
title: Beta‑VAE objective and disentanglement
description: Learn how the β coefficient in Beta‑VAE balances reconstruction and latent independence, its effect on disentanglement, and a toy code example.
track: deep-learning
updated: 2026-12-11
review: passed
---
Beta‑VAE is a variant of the variational autoencoder that introduces a scalar β ≥ 1 to weight the KL divergence term in the objective, encouraging independent latent factors.  

## Explanation  
The objective of a standard VAE is  
`L = E_{q(z|x)}[log p(x|z)] – KL(q(z|x) || p(z))`.  
Beta‑VAE replaces the KL term with β·KL, giving  
`L_β = E_{q(z|x)}[log p(x|z)] – β·KL(q(z|x) || p(z))`.  
Increasing β penalises deviations of the posterior from the prior more strongly, pushing the latent distribution toward the factorised prior p(z)=∏p(z_i). This reduces posterior correlations and promotes disentangled representations, but if β is too large the KL term dominates, leading to underfitting.  

## Example  
Consider a 2‑dimensional latent space with a simple MNIST dataset.  
```python
import torch, torch.nn as nn, torch.optim as optim
from torch.distributions import Normal

class BetaVAE(nn.Module):
    def __init__(self, beta=4.0):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 400), nn.ReLU(),
                                     nn.Linear(400, 4))
        self.decoder = nn.Sequential(nn.Linear(2, 400), nn.ReLU(),
                                     nn.Linear(400, 784), nn.Sigmoid())
        self.beta = beta

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = h[:, :2], h[:, 2:]
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        recon = self.decoder(z)
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return recon, kld * self.beta

model = BetaVAE(beta=4.0)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
```
Training with β=4.0 typically yields latent axes that correspond to digit rotation and thickness, whereas β=1.0 produces entangled axes.  

## Why it matters in interviews  
Interviewers often ask how to trade off reconstruction quality against disentanglement. Understanding the role of β allows candidates to justify hyperparameter choices, explain why a high β can lead to under‑reconstruction, and discuss how to validate disentanglement (e.g. using the β‑VAE metric).  

## Related terms  
- **KL divergence** – measures distance between posterior and prior.  
- **Reconstruction loss** – likelihood term, e.g. binary cross‑entropy.  
- **Latent dimensionality** – number of latent variables, affects capacity.  
- **β‑VAE metric** – quantitative score for disentanglement.  
- **Capacity‑controlled VAE** – gradually increases KL weight during training.  
- **InfoVAE** – alternative objective that uses MMD instead of KL.  

### Frequently asked questions  
#### What happens if β is set to 1?  
With β=1 the objective reduces to the standard VAE, prioritising reconstruction over latent independence; disentanglement is typically weak.  

#### Can β be annealed during training?  
Yes, a common strategy is to start with β=0 and linearly increase it to a target value, allowing the model to first learn a good reconstruction before enforcing independence.  

#### How does β relate to the β‑VAE metric?  
The β‑VAE metric measures how well each latent dimension captures a single ground‑truth factor; a higher β often improves this metric up to a point, after which the KL term dominates and the metric degrades.
