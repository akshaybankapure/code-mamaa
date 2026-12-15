---
title: Federated learning privacy guarantees and differential privacy
description: Learn how federated learning combines threat models, differential privacy mechanisms, and privacy‑loss evaluation to protect user data while training...
track: mlops
updated: 2026-12-15
review: flagged
---
Federated learning (FL) is a distributed training paradigm where model updates are computed locally on client devices and only aggregated centrally, preserving raw data on the edge. Differential privacy (DP) mechanisms add calibrated noise to these updates, ensuring that the presence or absence of any single client’s data cannot be inferred from the aggregated model.  

## Explanation  
FL assumes a threat model where an adversary may observe the aggregated updates or intercept communication between clients and the server. The goal is to prevent membership inference or reconstruction attacks. In DP‑FL, each client applies a local DP mechanism, typically the Gaussian mechanism: `noisy_update = local_update + N(0, σ²I)`. The noise scale σ is chosen to satisfy a target (ε, δ) privacy budget, where ε quantifies the multiplicative change in likelihood and δ is a small failure probability. The central server aggregates noisy updates, often using Federated Averaging, but the privacy loss is dominated by the local noise.  

Privacy loss is evaluated using the moments accountant or Rényi Differential Privacy (RDP) framework. For RDP, the privacy parameter α is increased with each aggregation round: `α_total = sum_i α_i`, and then converted to (ε, δ) via `ε = α_total * log(1/δ) + (α_total - 1) * log(1 + ε/α_total)`. This allows precise tracking of cumulative privacy loss over many rounds.  

## Example  
Suppose 100 clients train a logistic regression model for 10 rounds. Each client adds Gaussian noise with σ = 1.0 to its weight vector of dimension 50. Using RDP with α = 2, the per‑round privacy loss is `ε_round = 2 * log(1/δ) + (2 - 1) * log(1 + 1/2)`. Summing over 10 rounds gives `ε_total ≈ 10 * 0.693 = 6.93` for δ = 1e-5. This means an adversary’s advantage in distinguishing whether a particular client contributed data is bounded by exp(6.93) ≈ 1028, which is acceptable in many regulated settings.  

```python
import numpy as np

def local_update(data, labels, lr=0.01):
    # simple gradient step
    grad = np.mean((data @ w - labels)[:, None] * data, axis=0)
    return lr * grad

def add_noise(update, sigma=1.0):
    return update + np.random.normal(0, sigma, size=update.shape)

# client loop
for client in clients:
    upd = local_update(client.data, client.labels)
    noisy = add_noise(upd)
    send_to_server(noisy)
```  

## Why it matters in interviews  
Interviewers will probe your understanding of FL’s threat model, the necessity of local DP, and how to compute cumulative privacy loss. You should be able to explain the trade‑off between model utility and privacy budget, and describe how to tune σ and the number of rounds. Demonstrating familiarity with RDP or moments accountant shows depth in privacy accounting.  

## Related terms  
- **Federated Averaging algorithm** – the standard aggregation method in FL.  
- **Gaussian mechanism** – DP noise addition using a normal distribution.  
- **Rényi Differential Privacy (RDP)** – a privacy accounting framework for composing multiple DP mechanisms.  
- **Membership inference attack** – adversary attempts to determine if a data point was part of the training set.  
- **Privacy budget (ε, δ)** – parameters defining the strength of a DP guarantee.  
- **Centralised vs Decentralised training** – contrast between traditional model training and FL.  

## Frequently asked questions  
### What is the difference between local DP and global DP in FL?  
Local DP applies noise on each client’s update before transmission, protecting data at the source. Global DP would add noise after aggregation, protecting the final model but potentially leaking individual updates during transmission.  

### How does the number of clients affect the required noise level?  
With more clients, the aggregated noise variance decreases due to averaging, allowing a smaller σ for the same ε. However, the privacy loss per client remains the same, so the overall budget depends on the number of rounds rather than client count.  

### Can we use other DP mechanisms besides Gaussian in FL?  
Yes, Laplace or bounded‑sensitivity mechanisms can be used, but Gaussian is preferred for continuous updates and better utility‑privacy trade‑offs in high‑dimensional settings.
