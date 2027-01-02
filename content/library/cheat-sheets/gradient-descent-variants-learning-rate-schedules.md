---
title: Gradient descent variants and learning rate schedules
description: A concise cheat sheet covering SGD, momentum, RMSProp, Adam and common learning‑rate schedules with formulas, code snippets, defaults and quick self‑test.
track: ml-fundamentals
updated: 2027-01-02
review: passed
---
Gradient descent variants and learning‑rate schedules cheat sheet  
(optimisation fundamentals for ML interviews)

Stochastic gradient descent (SGD) updates parameters θ using a single or mini‑batch gradient gₜ:

`θₜ₊₁ = θₜ - ηₜ * gₜ`

where ηₜ is the step size. The variance of gₜ can slow convergence; momentum‑based and adaptive methods mitigate this.

## 1. Vanilla SGD & Step‑size decay

| Feature | Formula | Typical default | Rule of thumb |
|---------|---------|----------------|---------------|
| Constant η | `ηₜ = η₀` | 0.01 (dense) or 0.1 (sparse) | Good for quick prototyping; may need manual tuning. |
| Time‑based decay | `ηₜ = η₀ / (1 + λ t)` | λ = 1e‑4 | Decays slowly; keeps some learning throughout training. |
| Exponential decay | `ηₜ = η₀ * γ^t` | γ = 0.95 per epoch | Useful when you want rapid early progress then fine‑tuning. |
| Step decay | `ηₜ = η₀ * γ^{⌊t / s⌋}` | γ = 0.1, s = 10 epochs | Simple to implement; matches many library defaults. |
| Cosine annealing | `ηₜ = η_min + 0.5*(η₀-η_min)*(1+cos(π t / T))` | η_min = 0, T = total epochs | Works well with restarts (SGDR). |

**Use SGD when** the dataset fits in memory, you need deterministic updates, or you are training linear models where adaptive methods give little gain.

## 2. Momentum

Adds a velocity term vₜ that accumulates past gradients:

`vₜ = μ * vₜ₋₁ + ηₜ * gₜ`  
`θₜ₊₁ = θₜ - vₜ`

* μ (momentum coefficient) default = 0.9.  
* Nesterov momentum: compute `gₜ` at `θₜ - μ * vₜ₋₁` before the update.

**When to use**: convex problems with ill‑conditioned curvature; deep nets where plain SGD oscillates.

## 3. RMSProp (adaptive per‑parameter scaling)

`E[g²]ₜ = ρ * E[g²]ₜ₋₁ + (1-ρ) * gₜ²`  
`θₜ₊₁ = θₜ - ηₜ * gₜ / (√(E[g²]ₜ) + ε)`

* ρ ≈ 0.9, ε = 1e‑8, η₀ ≈ 0.001.  
* Keeps a moving average of squared gradients, preventing too large steps on frequently updated dimensions.

**When to use**: non‑stationary objectives, recurrent nets, or when you cannot afford a full‑batch estimate of curvature.

## 4. Adam (combines momentum & RMSProp)

```
mₜ = β₁ * mₜ₋₁ + (1-β₁) * gₜ
vₜ = β₂ * vₜ₋₁ + (1-β₂) * gₜ²
m̂ₜ = mₜ / (1-β₁^t)   # bias‑corrected
v̂ₜ = vₜ / (1-β₂^t)
θₜ₊₁ = θₜ - ηₜ * m̂ₜ / (√v̂ₜ + ε)
```

* Defaults: β₁ = 0.9, β₂ = 0.999, ε = 1e‑8, η₀ = 0.001.  
* Works well out‑of‑the‑box for most deep‑learning tasks.

**When to use**: large‑scale vision/NLP models, noisy gradients, or when you need fast convergence without extensive tuning.

## 5. Learning‑rate schedules for Adam

Adam still benefits from decay. Common patterns:

| Schedule | Formula (per epoch) | Typical parameters |
|----------|---------------------|---------------------|
| Linear warm‑up + decay | `ηₜ = η₀ * min(1, t / t_warm) * (1 - t / T)` | t_warm ≈ 5 % of total epochs |
| Cosine annealing (Adam) | Same as vanilla cosine, applied to η₀ | η₀ = 0.001, T = total epochs |
| Reduce‑on‑plateau | halve η when validation loss stalls > p epochs | p = 5, factor = 0.5 |

**Rule of thumb**: start with a warm‑up of 2–5 % of training steps; then switch to cosine or step decay.

## 6. Quick reference table

| Optimiser | η₀ | Momentum | Adaptive? | Typical ε | When to pick |
|-----------|----|----------|----------|----------|--------------|
| SGD | 0.01 | optional μ=0.9 | No | – | Small models, need reproducibility |
| SGD + Momentum | 0.01 | μ=0.9 | No | – | Convex or deep nets with smooth loss |
| RMSProp | 0.001 | – | Yes (sq‑grad) | 1e‑8 | RNNs, non‑stationary data |
| Adam | 0.001 | β₁=0.9 | Yes (mom + sq‑grad) | 1e‑8 | Most DL tasks, limited tuning time |

## 7. Code snippets (PyTorch)

```python
# vanilla SGD with step decay
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.0)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# SGD + Nesterov momentum
optimizer = torch.optim.SGD(model.parameters(),
                            lr=0.01,
                            momentum=0.9,
                            nesterov=True)

# RMSProp
optimizer = torch.optim.RMSprop(model.parameters(),
                                lr=0.001,
                                alpha=0.9,
                                eps=1e-8)

# Adam with cosine annealing
optimizer = torch.optim.Adam(model.parameters(),
                             lr=0.001,
                             betas=(0.9, 0.999),
                             eps=1e-8)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                        T_max=100)
```

## Quick self-test
- **Q1:** What term does momentum add to the SGD update?  
  **A:** A velocity vector `vₜ = μ vₜ₋₁ + η gₜ`.
- **Q2:** Which hyper‑parameter controls the decay speed in exponential decay?  
  **A:** The factor `γ` (e.g., 0.95 per epoch).
- **Q3:** In Adam, what are β₁ and β₂ used for?  
  **A:** β₁ averages first‑moment (mean) gradients; β₂ averages second‑moment (squared) gradients.
- **Q4:** When is a warm‑up phase beneficial?  
  **A:** Early training of large models (e.g., transformers) to avoid large initial updates.
- **Q5:** Which optimiser is most robust to poorly scaled features?  
  **A:** Adam (or RMSProp) because they adapt per‑parameter learning rates.

## Frequently asked questions
### How does Adam differ from RMSProp?
Adam adds a bias‑corrected first‑moment estimate (momentum) to RMSProp’s second‑moment scaling, giving both direction smoothing and per‑parameter step‑size adaptation.

### Can I use a learning‑rate schedule with SGD‑momentum?
Yes; schedules such as step decay, cosine annealing or ReduceLROnPlateau are applied to the base learning rate before the momentum term is added.

### Why does Adam sometimes fail to converge to the exact optimum?
Adam’s adaptive scaling can keep effective step sizes too large near minima; switching to a smaller η₀ or adding a final plain SGD fine‑tuning phase often resolves this.

### Is a larger batch size compatible with momentum?
Larger batches reduce gradient noise, allowing a higher momentum coefficient (μ ≈ 0.99) and often a larger base learning rate, following the linear scaling rule.
