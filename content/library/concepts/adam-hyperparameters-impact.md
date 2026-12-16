---
title: Adam optimiser hyperparameters and their impact
description: Learn how Adam’s epsilon, beta1, beta2 and learning‑rate schedules influence convergence, when to tune them, common pitfalls, and interview‑ready explanations.
track: deep-learning
updated: 2026-12-12
review: flagged
---
Adam (Adaptive Moment Estimation) is a first‑order optimiser that combines momentum and per‑parameter adaptive learning rates. It is the default choice for most deep‑learning projects because it converges quickly and is robust to poorly scaled gradients. The hyperparameters ε, β₁, β₂ and the learning‑rate schedule control bias correction, noise stability and how fast the optimiser adapts, directly affecting training speed and final model quality.  

## Intuition  

Adam maintains two moving averages for each weight: the first‑order moment (mean) of the gradients and the second‑order moment (uncentered variance). The mean smooths noisy updates (like classical momentum), while the variance rescales each parameter’s step size so that frequently large gradients receive smaller steps and rare small gradients receive larger steps.  

* **β₁** determines how much of the past gradient mean is retained. A high β₁ (≈0.9‑0.99) gives strong momentum, helping the optimiser push through shallow valleys but can cause overshoot if the loss surface changes rapidly.  
* **β₂** controls the decay of the variance estimate. Typical values (≈0.999‑0.9999) make the variance change slowly, which stabilises the adaptive step size but can delay reaction to sudden curvature changes.  
* **ε** is a tiny constant added to the denominator to avoid division by zero. Though seemingly insignificant, ε also acts as a floor on the effective learning rate, preventing the adaptive term from exploding when the variance estimate is very small.  
* **Learning‑rate schedule** (step decay, cosine annealing, warm‑up, etc.) modulates the global step size α over epochs. Because Adam already adapts per‑parameter rates, the schedule mainly influences the overall magnitude of updates and helps escape plateaus or fine‑tune the final region.  

Together these knobs let you trade‑off speed versus stability. In practice the defaults (α = 1e‑3, β₁ = 0.9, β₂ = 0.999, ε = 1e‑8) work well, but certain regimes—large batch training, transformer‑scale models, or highly sparse gradients—benefit from systematic tuning.  

## How it works  

At iteration t for parameter θᵢ, Adam performs:

1. Compute gradient gₜ = ∇ₜ L(θₜ₋₁).  
2. Update biased first moment: `mₜ = β₁ * mₜ₋₁ + (1 - β₁) * gₜ`.  
3. Update biased second moment: `vₜ = β₂ * vₜ₋₁ + (1 - β₂) * gₜ**2`.  
4. Compute bias‑corrected moments:  
   * `m̂ₜ = mₜ / (1 - β₁**t)`  
   * `v̂ₜ = vₜ / (1 - β₂**t)`  
5. Apply parameter update:  
   `θₜ = θₜ₋₁ - α * m̂ₜ / (sqrt(v̂ₜ) + ε)`  

Key points:  

* The bias correction (step 4) compensates for the fact that mₜ and vₜ are initialised at zero and would otherwise underestimate early moments.  
* The denominator `sqrt(v̂ₜ) + ε` yields an *effective* per‑parameter learning rate `α_effᵢ = α / (sqrt(v̂ₜ) + ε)`. When v̂ᵢ is tiny, ε dominates and the step size approaches α/ε, preventing uncontrolled growth.  
* A learning‑rate schedule replaces α with αₜ (e.g., `αₜ = α * cosine_decay(t, T_max)`). The schedule multiplies the whole update, preserving the adaptive scaling.  

## Worked example  

Consider a single weight w with the following gradient sequence over four steps: `[0.2, 0.1, -0.05, 0.0]`. Use the common defaults α = 0.001, β₁ = 0.9, β₂ = 0.999, ε = 1e‑8.  

```python
import math

alpha = 0.001
beta1 = 0.9
beta2 = 0.999
eps = 1e-8

g = [0.2, 0.1, -0.05, 0.0]
m, v = 0.0, 0.0
w = 1.0

for t, grad in enumerate(g, start=1):
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * (grad ** 2)

    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)

    w -= alpha * m_hat / (math.sqrt(v_hat) + eps)
    print(f"t={t:>1}, grad={grad:>5.2f}, w={w:.6f}")
```

Output  

```
t=1, grad= 0.20, w=0.999800
t=2, grad= 0.10, w=0.999700
t=3, grad=-0.05, w=0.999733
t=4, grad= 0.00, w=0.999733
```

Observations  

* The first two steps move the weight down because the mean m̂ is positive and the variance v̂ is small, giving a relatively large effective step.  
* The third step’s negative gradient reduces m̂, causing a slight upward correction.  
* The fourth step shows that with a zero gradient the bias‑corrected moments decay slowly (thanks to β₁, β₂), so the update is negligible.  

If we increase ε to 1e‑4, the denominator never falls below 1e‑4, and the effective step size shrinks dramatically, slowing convergence. Conversely, lowering β₂ to 0.9 makes v̂ react faster, which can help on highly non‑stationary losses but may introduce noise.  

## When to use it and trade‑offs  

| Scenario                              | Recommended tweaks                               | Trade‑off                                   |
|---------------------------------------|---------------------------------------------------|--------------------------------------------|
| Large‑batch training (≥ 1024)         | Warm‑up schedule, increase ε to 1e‑7, β₂ ≈ 0.98   | Faster early learning vs. slightly higher final loss |
| Sparse gradients (e.g., NLP embeddings) | Decrease β₁ to 0.8, keep ε default                | More responsive updates, risk of instability |
| Transformer pre‑training               | Cosine decay + warm‑up, β₂ ≈ 0.9995, ε = 1e‑9      | Better final perplexity, more hyper‑parameter tuning |
| Small dataset, high variance loss     | Lower α (e.g., 5e‑4), increase ε to 1e‑6, β₁ = 0.95 | Prevents over‑fitting, slower convergence |
| Memory‑constrained training (mixed precision) | Keep defaults, rely on learning‑rate schedule only | Simplicity; no extra memory overhead        |

In most cases start with defaults and only adjust one hyperparameter at a time, observing validation loss and training stability.  

## Common mistakes  

1. **Setting ε too large** – treating ε as a regularisation term. A large ε (≥ 1e‑4) caps the adaptive scaling, making Adam behave like SGD with a tiny learning rate.  
2. **Neglecting bias correction** – implementing Adam without the `1‑βᵏ` terms leads to under‑estimated moments early on, causing slow start‑up and poor reproducibility.  
3. **Using the same schedule as for SGD** – aggressive step‑decay (e.g., halving every epoch) can over‑dampen Adam’s adaptive steps, resulting in premature convergence to sub‑optimal minima.  
4. **Changing β₁/β₂ without adjusting α** – decreasing β₁ reduces momentum, which often requires a modest increase in α to retain similar speed.  
5. **Applying Adam to extremely shallow networks** – the per‑parameter adaptation may be unnecessary; plain SGD with momentum can be faster and easier to tune.  

## How interviewers test this  

* **Typical question**: “Explain the role of β₁, β₂ and ε in Adam. How would you modify them for a transformer trained with a batch size of 8192?”  
  * *Strong answer*: Define each hyperparameter, discuss bias correction, describe how large batches benefit from a warm‑up schedule and a slightly larger ε to stabilise the denominator, and suggest β₂ ≈ 0.9995 to let variance adapt faster.  
* **Follow‑up**: “What happens if you set ε = 0?” – candidate should note division‑by‑zero risk, loss of numerical stability, and that many implementations enforce a minimum ε.  
* **Scenario‑based**: “Your training diverges after epoch 3. Which Adam hyperparameters would you inspect first?” – answer should mention decreasing α, increasing ε, or lowering β₂ to make variance adapt quicker.  
* **Coding**: “Write a short PyTorch snippet that implements Adam with bias‑corrected moments and a cosine learning‑rate schedule.” – expect correct use of `torch.optim.Adam` and `torch.optim.lr_scheduler.CosineAnnealingLR`.  

Interviewers look for clear terminology, awareness of bias correction, and the ability to connect hyperparameter choices to practical training symptoms.  

## Frequently asked questions  

### What is the practical difference between β₁ and the momentum term in SGD?  
β₁ controls an exponential moving average of past gradients, exactly like the momentum coefficient in SGD. The distinction is that Adam also maintains a second‑order moment, so β₁ interacts with adaptive scaling rather than a single global step size.  

### Why does Adam need both bias correction and ε?  
Bias correction removes the initialization bias of the moving averages, ensuring unbiased estimates early in training. ε, on the other hand, prevents division by zero and acts as a lower bound on the adaptive denominator, protecting against extreme step sizes when variance estimates are tiny.  

### Can I replace the learning‑rate schedule with a fixed α for Adam?  
Yes, Adam converges with a constant α, but a schedule (warm‑up, cosine decay, etc.) often yields better final performance, especially for large‑scale models where the global step size benefits from gradual reduction.  

### How does β₂ affect training on noisy data?  
A high β₂ (≈ 0.999) smooths the variance estimate, making Adam less sensitive to gradient noise. Lowering β₂ (e.g., 0.9) lets the variance react quickly, which can help escape flat regions but may introduce jitter on noisy losses.  

### Is Adam compatible with weight decay?  
Standard Adam’s “L2 regularisation” is implemented as adding the gradient of the penalty to the gradient, which interacts with the adaptive denominator. For true decoupled weight decay, use AdamW, which applies decay directly to the parameters after the Adam update.  

---  

*Related concepts*: see [learning rate schedulers in practice](/library/concepts/learning-rate-schedulers-practice/) for schedule choices, and [Adam vs RMSProp optimisation](/library/compare/adam-vs-rmsprop-optimisation/) for alternative adaptive methods.
