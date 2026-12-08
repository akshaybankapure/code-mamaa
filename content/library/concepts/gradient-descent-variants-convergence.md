---
title: Gradient descent variants and convergence
description: Learn the intuition, formulas, convergence properties, and interview tips for batch, mini‑batch, stochastic gradient descent and adaptive methods like...
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
## Intuition

Think of the loss surface as a hilly landscape. Plain (batch) gradient descent looks at the entire landscape before taking a step downhill, guaranteeing a direction that points to the true steepest descent but at a high computational cost. Stochastic gradient descent (SGD) samples a single point on the landscape, producing a noisy direction that can jump out of narrow valleys but may wander. Mini‑batch SGD strikes a balance: it averages the gradient over a modest number of points, smoothing the noise while keeping each step cheap.

Momentum adds inertia: imagine a ball rolling down the hill that keeps part of its velocity from previous steps, allowing it to roll through small bumps. RMSProp and Adam further adapt the step size per parameter based on recent gradient magnitudes, akin to automatically tightening or loosening the steering wheel depending on how rough the terrain feels.

Convergence behaviour follows from these analogies. Batch GD converges deterministically under convex losses with a fixed learning rate that satisfies `0 < η < 2/L` (L = Lipschitz constant of the gradient). SGD converges in expectation with a diminishing learning rate, typically `η_t = η0 / (1 + λ t)`. Momentum and Adam accelerate convergence on ill‑conditioned problems but can introduce non‑convex dynamics; they often converge faster in practice but lack the same simple guarantees as plain GD.

## How it works

### 1. Batch Gradient Descent
For parameters `θ` and loss `J(θ) = (1/N) Σ_i ℓ(f(x_i;θ), y_i)`:

```
g = (1/N) * sum_{i=1}^N ∇_θ ℓ_i
θ ← θ - η * g
```

All `N` training examples are used to compute `g` each iteration.

### 2. Stochastic Gradient Descent
Pick a random index `i_t` at iteration `t`:

```
g_t = ∇_θ ℓ_{i_t}
θ ← θ - η_t * g_t
```

`η_t` usually decays: `η_t = η0 / (1 + λ t)`.

### 3. Mini‑batch Gradient Descent
Select a batch `B_t` of size `m` (e.g., 32 or 128):

```
g_t = (1/m) * sum_{i∈B_t} ∇_θ ℓ_i
θ ← θ - η_t * g_t
```

### 4. Momentum
Maintain a velocity vector `v`:

```
v ← β * v + η_t * g_t
θ ← θ - v
```

`β ∈ [0,1)` controls how much past gradients influence the current step. Nesterov momentum computes the gradient at the look‑ahead position: `g_t = ∇_θ ℓ(θ - β*v)` before the update.

### 5. RMSProp
Track an exponentially decaying average of squared gradients `s`:

```
s ← ρ * s + (1-ρ) * g_t^2   # element‑wise square
θ ← θ - η_t * g_t / (sqrt(s) + ε)
```

`ρ` (often 0.9) determines the memory length; `ε` prevents division by zero.

### 6. Adam (Adaptive Moment Estimation)
Combine momentum (`m`) and RMSProp (`v`):

```
m ← β1 * m + (1-β1) * g_t          # first moment
v ← β2 * v + (1-β2) * g_t^2        # second moment
m̂ = m / (1 - β1^t)                # bias‑corrected
v̂ = v / (1 - β2^t)
θ ← θ - η_t * m̂ / (sqrt(v̂) + ε)
```

Typical defaults: `β1=0.9`, `β2=0.999`, `ε=1e-8`.

### Convergence notes
* **Convex, smooth loss**: Batch GD with constant `η < 2/L` converges sub‑linearly (O(1/k)). If the loss is additionally **strongly convex**, the convergence becomes linear.  
* **Strongly convex**: SGD with `η_t = η0 / t` yields an expected sub‑optimality of `O(log t / t)`. With iterate averaging the rate improves to `O(1/t)`.  
* **Non‑convex deep nets**: No guarantee of global optimum; empirical studies show Adam often reaches lower training loss faster, but recent work warns of possible divergence if `η` is too large.  
* **Learning‑rate schedules** (step decay, cosine annealing) improve final accuracy for all variants by reducing `η` after the loss plateaus.

## Worked example

Below is a minimal PyTorch script that trains a linear regression model on a synthetic dataset using four optimisers: batch GD, SGD, Momentum, and Adam. The code prints the loss after each epoch so you can see convergence speed.

```python
import torch
from torch import nn

# Synthetic data: y = 3x + 2 + noise
torch.manual_seed(0)
X = torch.randn(1000, 1)
y = 3 * X + 2 + 0.1 * torch.randn_like(X)

model = nn.Linear(1, 1, bias=True)

def train(opt, name):
    criterion = nn.MSELoss()
    for epoch in range(20):
        # Batch GD: use full data each step
        if isinstance(opt, torch.optim.SGD) and opt.defaults['momentum'] == 0 and opt.defaults['lr'] == 0.1:
            pred = model(X)
            loss = criterion(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            # Mini‑batch (size 64) for other optimisers
            perm = torch.randperm(X.size(0))
            for i in range(0, X.size(0), 64):
                idx = perm[i:i+64]
                xb, yb = X[idx], y[idx]
                pred = model(xb)
                loss = criterion(pred, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        if epoch % 5 == 0:
            print(f'{name} epoch {epoch:02d} loss {loss.item():.4f}')

# Initialise separate models for fair comparison
models = {k: nn.Linear(1,1) for k in ['Batch','SGD','Momentum','Adam']}
optimisers = {
    'Batch': torch.optim.SGD(models['Batch'].parameters(), lr=0.1),
    'SGD': torch.optim.SGD(models['SGD'].parameters(), lr=0.01),
    'Momentum': torch.optim.SGD(models['Momentum'].parameters(), lr=0.01, momentum=0.9),
    'Adam': torch.optim.Adam(models['Adam'].parameters(), lr=0.01)
}

for name, opt in optimisers.items():
    model = models[name]
    train(opt, name)
```

**What you observe**  
* Batch GD (large `η=0.1`) drops loss dramatically in the first few epochs but plateaus.  
* SGD with a small constant step makes slow but steady progress.  
* Momentum accelerates SGD, reaching low loss in fewer epochs.  
* Adam converges fastest, adapting per‑parameter step sizes.

## When to use it and trade‑offs

| Variant | Typical batch size | Memory | Speed per epoch | Convergence speed | Sensitivity to learning‑rate | Best use case |
|---------|-------------------|--------|-----------------|-------------------|------------------------------|----------------|
| Batch GD | N (full data) | High | Low (many ops) | Stable, linear (convex) | Low (large η possible) | Small datasets, convex problems |
| SGD | 1 | Minimal | Very high | Requires decay schedule | High (noisy updates) | Very large datasets, online learning |
| Mini‑batch | 32‑256 | Moderate | Moderate | Good practical trade‑off | Moderate | Deep learning, GPU‑accelerated training |
| Momentum | Mini‑batch | Same as SGD | Same | Faster on ill‑conditioned surfaces | Moderate | CNNs, RNNs where curvature varies |
| RMSProp | Mini‑batch | Same + per‑param cache | Same | Handles non‑stationary objectives | Low (adaptive) | Recurrent nets, reinforcement learning |
| Adam | Mini‑batch | Same + two caches | Same | Often fastest early training | Low (default works) | Transformers, large‑scale vision models |

Choose the simplest variant that meets your time and resource constraints. If training stalls, try adding momentum or switching to Adam before tuning learning‑rate schedules.

## Common mistakes

1. **Using a constant large learning rate with SGD** – the noise will cause divergence. Always decay `η` or use an adaptive method.  
2. **Forgetting bias‑correction in Adam** – early iterations underestimate `m̂` and `v̂`, leading to overly **small** steps and slower learning.  
3. **Mixing momentum with RMSProp incorrectly** – Adam already incorporates momentum; stacking them can double‑count velocity and destabilise training.  
4. **Setting batch size equal to dataset size unintentionally** – this turns mini‑batch code into batch GD, negating the benefits of stochasticity.  
5. **Neglecting weight decay (L2 regularisation) when using Adam** – Adam’s adaptive steps can amplify over‑fitting; explicit decay (`weight_decay` argument) is recommended.  

## How interviewers test this

* **Conceptual question**: “Explain the difference between batch, mini‑batch and stochastic gradient descent.” A strong answer mentions data usage per update, computational cost, variance of the gradient estimate, and typical batch‑size ranges.  
* **Algorithmic walk‑through**: “Write the update rule for momentum and explain why it can accelerate convergence.” Expect the candidate to write `v ← βv + ηg; θ ← θ - v` and discuss inertia and smoothing of oscillations.  
* **Convergence discussion**: “Under what conditions does plain GD guarantee convergence?” Look for Lipschitz continuity of the gradient and a learning rate bound `0 < η < 2/L`.  
* **Practical scenario**: “Your training loss plateaus after 10 epochs on a deep net. Which optimiser tweak would you try first?” Good answers: reduce learning rate, switch to Adam, or add a learning‑rate schedule.  
* **Follow‑ups**: “Why might Adam fail to converge on some convex problems?” Candidate should mention the lack of a decreasing learning‑rate schedule and possible non‑monotonic behaviour of adaptive methods.  

Interviewers may also ask you to compare Adam with RMSProp or to sketch a simple Python loop that implements SGD with momentum.

## Frequently asked questions

### How does the batch size affect the variance of the gradient estimate?
A larger batch reduces variance because the gradient is averaged over more samples, yielding a direction closer to the true gradient. Smaller batches increase variance, which can help escape shallow minima but may require a smaller learning rate.

### When should I prefer RMSProp over Adam?
RMSProp adapts learning rates without momentum bias‑correction, making it slightly lighter computationally. It can be preferable when memory is tight or when you want a simpler adaptive method for recurrent networks.

### Does momentum guarantee faster convergence for all problems?
No. Momentum helps on ill‑conditioned or highly curved loss surfaces, but on well‑conditioned convex problems plain GD may already be optimal. Excessive momentum (`β` close to 1) can cause overshoot.

### Why is bias‑correction needed in Adam?
The moving averages `m` and `v` are initialised at zero, so early updates are biased toward zero. Dividing by `(1-β^t)` removes this bias, ensuring the estimates are unbiased after enough steps.

### Can I use a constant learning rate with Adam?
You can, and many practitioners do, but for guaranteed convergence on convex problems a diminishing schedule is theoretically required. In practice, a modest constant rate (e.g., 1e-3) works well for deep nets.

### How do learning‑rate schedules interact with adaptive methods?
Even adaptive methods benefit from schedule‑based decay: after the loss plateaus, reducing `η` refines the solution and mitigates the “adaptive noise” that persists with a fixed rate. Common schedules include step decay, cosine annealing, or linear warm‑up followed by decay.
