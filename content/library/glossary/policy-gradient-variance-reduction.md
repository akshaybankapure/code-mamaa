---
title: Reinforcement learning policy gradient variance reduction
description: Learn how policy gradient variance reduction techniques like baselines, GAE, and entropy regularisation improve RL training stability and sample efficiency.
track: ml-system-design
updated: 2026-12-12
review: passed
---
Reinforcement learning policy gradient variance reduction refers to methods that lower the stochasticity of gradient estimates in policy optimisation, enabling faster convergence and more stable learning.  

## Explanation  
Policy gradients estimate the gradient of expected return with respect to policy parameters:  
`∇θ J(θ) ≈ 1/N Σ_i ∇θ log πθ(a_i|s_i) * G_i`  
where `G_i` is the return following action `a_i`. The variance of `G_i` is high, especially in long‑horizon tasks.  
Baselines subtract a state‑dependent value `b(s)` from `G_i` without biasing the estimate:  
`∇θ J(θ) ≈ 1/N Σ_i ∇θ log πθ(a_i|s_i) * (G_i - b(s_i))`.  
The optimal baseline that minimizes variance is the state value `V(s)`; the advantage function `A(s,a) = Q(s,a) - V(s)` is then the centered return. Generalised Advantage Estimation (GAE) blends multi‑step returns with a decay factor `λ` to trade bias for variance:  
`A_t = Σ_{l=0}^∞ (γλ)^l δ_{t+l}` where `δ_t = r_t + γV(s_{t+1}) - V(s_t)`.  
Entropy regularisation adds `-β H(πθ(·|s))` to the objective, encouraging exploration and smoothing the policy distribution.  

## Example  
Suppose a two‑action bandit with rewards 1 or 0. A vanilla policy gradient with return `G` has variance 0.25.  
Using a baseline equal to the mean reward (0.5) does not change the variance of the rewards (still 0.25), but it centers the advantage, which reduces the variance of the gradient estimator:  
```python
import numpy as np
rewards = np.array([1,0,1,0])
baseline = rewards.mean()
adv = rewards - baseline
var = np.var(adv)  # 0.25
```
With GAE (`γ=0.9, λ=0.95`) on a 5‑step trajectory, the advantage estimates have lower variance than raw returns, leading to a more stable policy update.  

## Why it matters in interviews  
Interviewers test understanding of variance reduction because it is central to scalable RL.  
They may ask how a baseline changes the gradient estimator or request a derivation of GAE.  
Demonstrating knowledge of entropy regularisation shows awareness of exploration–exploitation trade‑offs.  

## Related terms  
- **Baseline** – a state‑dependent value subtracted from returns to reduce variance.  
- **Generalised Advantage Estimation (GAE)** – a bias–variance trade‑off technique combining multi‑step returns.  
- **Entropy regularisation** – a penalty on policy entropy to encourage exploration.  
- **Actor‑Critic** – a framework where the critic estimates the baseline or value function.  
- **REINFORCE** – the vanilla policy gradient algorithm without variance reduction.  

### Frequently asked questions  
#### What is the effect of a high entropy coefficient?  
A high coefficient forces the policy to stay close to uniform, which can slow exploitation but improve exploration, useful early in training.  

#### Can GAE introduce bias?  
Yes, GAE trades some bias for reduced variance; the bias depends on the choice of `λ` and the accuracy of the value function.  

#### Why is a baseline unbiased?  
Subtracting a baseline that depends only on the state does not change the expected value of the gradient because `E[∇θ log πθ(a|s)] = 0`.
