---
title: Optimization pitfalls: vanishing/exploding gradients
description: Learn why gradients vanish or explode in deep networks, how to detect the issue, and practical fixes such as batch‑norm, residual links, proper init, and...
track: ml-fundamentals
updated: 2026-12-11
review: flagged
---
What are vanishing and exploding gradients, and why do they matter?  
When training deep neural nets, gradients can shrink to near‑zero (vanishing) or grow without bound (exploding). Both hinder learning: the former stalls weight updates, the latter causes numerical instability and divergence, preventing the model from reaching a good solution.

## Intuition

Back‑propagation passes the error signal from the output layer back to earlier layers by repeatedly multiplying by the local Jacobian matrix. If the Jacobian’s singular values are consistently smaller than one, each multiplication damps the signal, so by the time it reaches the first layers the gradient is effectively zero—this is the vanishing‑gradient problem. Conversely, if the singular values are larger than one, the error signal is amplified exponentially, leading to exploding gradients that can overflow floating‑point representations or cause the optimizer to take steps that overshoot minima.

Two practical contributors dominate:

1. **Saturating activations** such as sigmoid or tanh have derivatives that approach zero for large positive or negative inputs. When many units operate in the saturated region, the product of derivatives becomes tiny.  
2. **Weight scale**: Random initialisation that does not respect the activation’s variance can produce Jacobians with average norm far from one. A weight matrix with large variance pushes activations into saturation, while a matrix with very small variance yields tiny derivatives.

Depth magnifies these effects because the same scaling factor is applied layer after layer. Even a modest bias (e.g., average Jacobian norm = 0.9) leads to a gradient that is `0.9^L` after `L` layers; for `L = 50` the factor is ≈ 0.005, effectively vanishing. The opposite bias (norm = 1.1) yields `1.1^50 ≈ 117`, causing explosion.

## How it works

1. **Forward pass**  
   For layer `l` compute pre‑activation `z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}` and activation `a^{(l)} = σ(z^{(l)})`.  

2. **Backward pass**  
   The error signal (gradient of loss `L` w.r.t. pre‑activation) obeys  
   `δ^{(l)} = (W^{(l+1)})^T δ^{(l+1)} ⊙ σ'(z^{(l)})`,  
   where `⊙` denotes element‑wise product.  

3. **Recursive expansion**  
   Unfolding the recursion gives  
   `δ^{(l)} = (Π_{k=l+1}^{L} W^{(k)T} diag(σ'(z^{(k)}))) δ^{(L)}`.  
   The product of matrices determines the magnitude of the gradient reaching layer `l`.  

4. **Spectral‑norm view**  
   Let `ρ_k = ‖W^{(k)}‖_2` be the largest singular value of `W^{(k)}` and `α_k = max_i |σ'(z^{(k)}_i)|`. A sufficient condition for stable gradients is  
   `Π_{k=l+1}^{L} (ρ_k α_k) ≈ 1`.  
   If the average `ρ_k α_k` is less than one, gradients vanish; if greater than one, they explode.  

5. **Key formulas**  
   - Gradient for weights: `∂L/∂W^{(l)} = δ^{(l)} (a^{(l-1)})^T`.  
   - Condition for variance preservation (Xavier init for tanh): `Var(W_{ij}) = 1 / fan_in`.  
   - Condition for ReLU (He init): `Var(W_{ij}) = 2 / fan_in`.  

6. **Detection**  
   *Gradient norm monitoring*: compute `‖δ^{(l)}‖` for each layer each iteration; a monotonic decline or blow‑up signals a problem.  
   *Loss behaviour*: loss plateaus at a high value (vanishing) or becomes NaN/inf (exploding).  
   *Activation histograms*: many activations clustered at extremes indicate saturation.

## Worked example

The following script builds a 6‑layer fully‑connected network, runs a single forward‑backward pass on random data, and prints the gradient norm at each layer. Adjusting the weight scale demonstrates both failure modes.

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_prime(x):
    return (x > 0).astype(float)

def init_weights(l_in, l_out, scale):
    return np.random.randn(l_out, l_in) * scale

np.random.seed(42)
layers = 6
fan_in = 4
scale = 0.5          # try 0.5 for vanishing, 2.0 for exploding
W = [init_weights(fan_in if i == 0 else fan_in, fan_in, scale) for i in range(layers)]
b = [np.zeros((fan_in, 1)) for _ in range(layers)]

# Dummy input and dummy loss gradient (1 at output)
a = np.random.randn(fan_in, 1)
activations = [a]

# Forward pass
for i in range(layers):
    z = W[i] @ a + b[i]
    a = relu(z)
    activations.append(a)

# Backward pass
delta = np.ones_like(a)  # dL/dz at output
for i in reversed(range(layers)):
    z = W[i] @ activations[i] + b[i]
    delta = W[i].T @ delta * relu_prime(z)
    grad_norm = np.linalg.norm(delta)
    print(f'Layer {i+1:>2} gradient norm: {grad_norm:.4e}')
```

*Output with `scale = 0.5`* (vanishing) shows a rapid decay, e.g. `1.2e-01 → 3.4e-03 → 9.1e-05`.  
*Output with `scale = 2.0`* (exploding) quickly climbs to `2.3e+02 → 5.1e+03 → 1.1e+05`.  

The same code can be wrapped in a PyTorch loop, where `torch.nn.utils.clip_grad_norm_` can be applied after `loss.backward()` to bound the norm.

## When to use it and trade‑offs

| Scenario                                          | Recommended remedy(s)                                          | Trade‑off / cost |
|---------------------------------------------------|----------------------------------------------------------------|------------------|
| Deep MLP with sigmoid/tanh activations            | Switch to ReLU/Leaky ReLU, use Xavier init for tanh, He init for ReLU | May introduce dead ReLUs; requires re‑tuning |
| Any deep net (≥ 30 layers)                        | Insert Batch Normalisation after each linear/conv layer       | Extra memory for running statistics; slight compute overhead |
| Very deep CNN (ResNet‑style)                     | Add residual (skip) connections; keep identity path unaltered | More parameters, need careful weight‑sharing if using bottlenecks |
| Training with high learning rate or noisy gradients | Gradient clipping (`max_norm ≈ 1.0` for Adam, `5.0` for SGD)   | May dampen useful signal; choose clip value empirically |
| Recurrent networks (RNN, LSTM) with long sequences | Use orthogonal initialisation, gated cells, or layer normalisation | Orthogonal init is more expensive; gated cells increase model size |
| Mixed‑precision training (FP16)                  | Combine loss scaling with clipping to avoid overflow            | Loss scaling adds a hyper‑parameter; must monitor for under‑flow |

## Common mistakes

| Mistake | Why it hurts | Correct practice |
|---------|--------------|------------------|
| **Applying batch norm without learnable `γ` and `β`** | Normalisation removes useful scale, forcing later layers to learn from scratch | Keep `γ` (scale) and `β` (shift) as trainable parameters |
| **Using a single global learning rate for all layers** | Early layers may need smaller updates because gradients are already small | Use layer‑wise LR (e.g., smaller LR for lower layers) or learning‑rate schedules |
| **Clipping gradients to zero** | Eliminates the gradient entirely, stopping learning | Clip to a reasonable norm (e.g., 1–5) rather than hard‑thresholding each component |
| **Initializing with uniform `[-1, 1]` regardless of activation** | Violates variance preservation, leading to saturation or explosion | Follow He or Xavier formulas based on activation |
| **Neglecting to monitor gradient norms** | Problems go unnoticed until loss becomes NaN | Log `‖δ^{(l)}‖` per epoch; visualise with a simple line plot |
| **Relying solely on ReLU to solve vanishing gradients** | ReLU can die if inputs are negative; gradient becomes exactly zero | Use Leaky ReLU (`α≈0.01`) or Parametric ReLU, and ensure weight init keeps activations positive early on |

## How interviewers test this

* **Conceptual question** – “Explain the mathematical reason behind vanishing gradients and give two architectural tricks that mitigate it.”  
  *Strong answer*: describe Jacobian multiplication, the role of activation derivative, and mention batch normalisation (re‑centering/scaling) plus residual connections (identity path).  

* **Follow‑up probing** – “Why does He initialisation work for ReLU but not for tanh?” – Expect discussion of variance preservation and the fact that ReLU’s derivative is 1 for half the inputs, so variance doubles.  

* **Coding exercise** – “Write a PyTorch training loop that prints the gradient norm of each layer and applies gradient clipping at 1.0.” – Candidate should show `loss.backward()`, `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`, and a loop over `p.grad.norm()`.

* **Design scenario** – “Your 100‑layer ResNet fails to converge, loss stays at 2.3 after many epochs. List the minimal changes you would make.” – Desired answer: (1) verify He init, (2) add batch norm after each conv, (3) ensure residual connections are identity‑preserving, (4) possibly lower LR or add warm‑up schedule.

* **Theoretical derivation** – “Show that for a linear network with weight matrices `W_i`, the gradient norm scales with the product of singular values.” – Candidate should write `‖δ^{(0)}‖ = (Π_i σ_max(W_i)) ‖δ^{(L)}‖` and discuss the exponential effect.

* **Practical debugging** – “How would you detect exploding gradients in a training run that does not crash but learns very slowly?” – Answer: monitor gradient norms, look for sudden spikes, check for NaN/inf in activations, and examine loss curve for sudden jumps.

## Frequently asked questions

### How does batch normalisation affect the gradient flow?
Batch norm normalises each mini‑batch’s pre‑activation to zero mean and unit variance, then applies learned scale (`γ`) and shift (`β`). This keeps the activation’s derivative close to 1, preventing the product of small derivatives that cause vanishing gradients, while also smoothing the loss landscape for faster optimisation.

### Why are residual connections effective for very deep nets?
A residual block computes `x_{l+1}=x_l+F(x_l)`. During back‑propagation the gradient becomes `∂L/∂x_l = ∂L/∂x_{l+1} (I + ∂F/∂x_l)`. The identity term `I` guarantees that even if `∂F/∂x_l` is near zero, the gradient can still flow unchanged, eliminating the exponential decay seen in plain deep stacks.

### Can exploding gradients be fixed by lowering the learning rate alone?
A smaller learning rate reduces the step size but does not stop the gradient magnitude from growing during back‑propagation. Exploding gradients typically require clipping or better initialisation; otherwise the optimizer will still receive excessively large updates that can destabilise training.

### Does using ReLU guarantee no vanishing gradients?
ReLU’s derivative is 1 for positive inputs, so it avoids saturation‑induced vanishing. However, if many units output zero (negative pre‑activation), their gradient is exactly zero, leading to “dying ReLUs”. Moreover, poorly scaled weights can still push most activations into the negative regime, effectively vanishing the gradient.

### How do I choose between gradient clipping and weight regularisation?
Gradient clipping is a reactive technique applied per‑step to bound the magnitude of the update; it protects against occasional spikes. Weight regularisation (e.g., L2 decay) influences the overall scale of the parameters throughout training, reducing the chance of systematic explosion. Use clipping when you observe sudden norm spikes; use regularisation for generalisation and to keep weights in a stable range.
