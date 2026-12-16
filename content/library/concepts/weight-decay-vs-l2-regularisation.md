---
title: Weight decay vs L2 regularisation in optimisers
description: Learn the precise difference between explicit weight decay and the implicit L2 penalty in optimisers, how each is implemented, and when to prefer one over...
track: deep-learning
updated: 2026-12-12
review: passed
---
## Intuition

Both techniques aim to keep model parameters small, thereby reducing variance and improving generalisation.  
* **L2 regularisation** adds a term `λ‖w‖²` to the loss function. During back‑propagation the gradient of this term (`2λw`) is added to the gradient of the data loss, nudging each weight toward zero proportionally to its current magnitude.  
* **Weight decay** directly scales the weights after each gradient step: `w ← (1‑η·λ)·w`. The decay factor is independent of the loss gradient; it simply shrinks the parameters by a constant factor before the optimiser’s update is applied.

When the optimiser is plain stochastic gradient descent (SGD) with a fixed learning rate **and the L2 term is defined as `L_data + (λ/2)‖w‖²`**, the two formulations produce mathematically identical updates. With the loss defined as `L_data + λ‖w‖²` (as used in this page) the L2 update factor is `(1‑2ηλ)`, which differs from the weight‑decay factor `(1‑ηλ)`. With adaptive methods (Adam, RMSProp, etc.) the scaling of the gradient differs, so the effective regularisation strength diverges. This is why many libraries expose a separate “weight_decay” argument for Adam that implements the decay‑before‑update rule rather than adding an L2 term to the loss.

## How it works

### L2 regularisation (implicit)

1. Define the regularised loss: `L_reg(w) = L_data(w) + λ·‖w‖²`.
2. Compute the gradient of the total loss: `g = ∇_w L_data + 2λw`.
3. Feed `g` to the optimiser (SGD, Adam, …) unchanged.

For SGD the update is  

`w ← w - η·(∇_w L_data + 2λw)`  

which can be rearranged to  

`w ← (1 - 2ηλ)·w - η·∇_w L_data`.

The factor `(1‑2ηλ)` multiplies the weights **after** the gradient step, so the decay amount depends on the learning rate η.

### Explicit weight decay (decoupled)

1. Compute the gradient of the data loss only: `g = ∇_w L_data`.
2. Apply the optimiser’s update rule to obtain a provisional new weight `w'`.
3. Multiply the provisional weight by the decay factor:  

`w ← (1 - η·λ)·w'`.

For Adam, the pseudo‑code (simplified) is:

```python
# m, v are Adam's first and second moment estimates
m = β1 * m + (1 - β1) * g
v = β2 * v + (1 - β2) * (g ** 2)
m_hat = m / (1 - β1**t)
v_hat = v / (1 - β2**t)
w_prime = w - η * m_hat / (np.sqrt(v_hat) + ε)
w = (1 - η * λ) * w_prime   # explicit weight decay
```

Key differences:

| Aspect                     | L2 regularisation                         | Explicit weight decay                         |
|----------------------------|-------------------------------------------|-----------------------------------------------|
| Gradient contribution      | `2λw` added to gradient                   | none (gradient unchanged)                     |
| Decay factor               | `(1 - 2ηλ)` (depends on η)               | `(1 - ηλ)` (same factor for any optimiser)   |
| Interaction with Adam’s adaptive scaling | Regularisation is scaled by per‑parameter learning rates derived from `v` | Decay is applied after scaling, independent of `v` |
| Implementation in libraries| `weight_decay=0` + manual `λ·‖w‖²` term   | `weight_decay=λ` argument in Adam, RMSProp, etc. |

Because Adam’s effective per‑parameter step size is `η / (sqrt(v) + ε)`, the L2 term is divided by the same denominator, making the regularisation strength **parameter‑specific**. Explicit decay applies a uniform multiplicative shrinkage, preserving the intended λ regardless of the adaptive scaling.

## Worked example

Consider a single weight `w = 0.5`, learning rate `η = 0.01`, and regularisation coefficient `λ = 0.1`. The data gradient at this step is `g = 0.4`.

### L2 regularisation with SGD

```python
import numpy as np

w = 0.5
eta = 0.01
lam = 0.1
g = 0.4

# L2 adds 2*lam*w to the gradient
g_reg = g + 2 * lam * w
w_new = w - eta * g_reg
print(w_new)   # 0.5 - 0.01*(0.4 + 0.1) = 0.495
```

The weight shrinks by `0.005`.

### Explicit weight decay with Adam (one step, β1=β2=0.9, ε=1e‑8)

```python
import numpy as np

w = 0.5
eta = 0.01
lam = 0.1
g = 0.4
beta1, beta2 = 0.9, 0.9
eps = 1e-8

m = beta1 * 0 + (1 - beta1) * g          # first moment
v = beta2 * 0 + (1 - beta2) * (g ** 2)   # second moment
m_hat = m / (1 - beta1)                  # bias‑corrected
v_hat = v / (1 - beta2)

w_prime = w - eta * m_hat / (np.sqrt(v_hat) + eps)
w_new = (1 - eta * lam) * w_prime
print(w_new)   # ≈ 0.4895
```

The output is approximately `0.4895`. The adaptive denominator in Adam reduces the size of the gradient step, so the weight change from the data gradient is smaller than in plain SGD; the decay factor `(1‑ηλ)=0.999` is then applied *after* the Adam update.

## When to use it and trade‑offs

| Scenario                              | Preferred method | Reasoning |
|---------------------------------------|------------------|-----------|
| Simple convex problems, SGD only      | L2 regularisation | Identical behaviour (when loss uses `(λ/2)‖w‖²`), easier to express as loss term |
| Training with Adam or RMSProp         | Explicit weight decay | Decouples λ from adaptive learning rates, yields predictable regularisation |
| Need to share λ across experiments    | Explicit weight decay | Same λ works regardless of learning‑rate schedule |
| Want to penalise only a subset of params (e.g., bias terms) | L2 regularisation (add term selectively) | Can exclude biases by omitting them from the penalty |
| Very large models where memory is tight | Explicit weight decay | No extra loss term needed; the optimizer handles decay internally |

## Common mistakes

1. **Setting both L2 loss term and weight_decay** – results in double regularisation, often causing under‑fitting.
2. **Assuming λ has the same effect across optimisers** – a λ that works with SGD may be too weak or too strong with Adam because the L2 term is scaled by Adam’s per‑parameter step size.
3. **Applying weight decay to bias or batch‑norm parameters** – these parameters typically should not be decayed; most libraries provide a `no_decay` mask for this purpose.
4. **Confusing learning‑rate schedules with decay** – learning‑rate schedules change η over epochs; weight decay multiplies the parameters, not the learning rate.
5. **Neglecting interaction with gradient clipping** – clipping limits the gradient magnitude before decay; if clipping is aggressive, the regularisation effect may be diminished.

## How interviewers test this

* **Direct definition** – “Explain the difference between weight decay and L2 regularisation.” A strong answer mentions the loss‑term vs. post‑update scaling, and notes equivalence only for vanilla SGD (or when the loss uses a ½ factor).
* **Implementation question** – “Show how you would add weight decay to Adam in PyTorch.” Expect code that multiplies the parameter tensor after the Adam step or uses `torch.optim.Adam(..., weight_decay=λ)`.
* **Scenario analysis** – “You observe that increasing λ improves validation loss when training with SGD but hurts it with Adam. Why?” The answer should discuss adaptive scaling of the L2 term.
* **Follow‑up** – “How would you exclude bias and batch‑norm parameters from decay?” Look for mention of parameter groups or masks.
* **Trade‑off discussion** – “When might you prefer L2 over explicit decay?” Expect reference to convex optimisation or simplicity.

## Frequently asked questions

### How does weight decay interact with learning‑rate schedules?

The decay factor is `(1‑η·λ)`. If η is reduced by a scheduler, the effective shrinkage per step also reduces, so the overall regularisation strength diminishes over time unless λ is increased accordingly.

### Can weight decay be applied to embeddings or word‑vectors?

Yes, but it is common to use a smaller λ for embeddings because they are high‑dimensional and often pretrained. Some pipelines keep a separate `no_decay` list for embedding tables.

### Does weight decay affect the bias term?

Typically bias and batch‑norm parameters are excluded because shrinking them does not improve generalisation and can harm model capacity. Use optimizer parameter groups to set `weight_decay=0` for those tensors.

### Is L2 regularisation equivalent to a Gaussian prior on weights?

In a Bayesian view, adding `λ‖w‖²` to the loss corresponds to a zero‑mean isotropic Gaussian prior with variance `1/(2λ)`. Explicit weight decay does not have a direct probabilistic interpretation because it acts after the gradient step.

### Why do some papers report “Adam with weight decay” instead of “Adam with L2”?

Because the authors implement the decoupled version, which preserves the intended λ regardless of Adam’s adaptive learning rates. This distinction is now standard in most deep‑learning libraries.
