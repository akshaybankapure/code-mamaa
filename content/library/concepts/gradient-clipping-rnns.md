---
title: Gradient clipping techniques for RNNs
description: Learn why gradient clipping stabilises RNN training, the maths behind norm‑ and value‑based methods, practical code, trade‑offs and interview tips.
track: deep-learning
updated: 2026-12-12
review: passed
---
Recurrent neural networks are prone to exploding gradients, which can cause loss divergence and numerical overflow. Gradient clipping rescales or caps those large updates, keeping training stable and allowing deeper time‑step unrolling.

## Intuition  

When back‑propagating through many recurrent steps, each Jacobian multiplication can amplify small errors. If the gradient norm exceeds a reasonable scale, the optimiser takes a step that overshoots minima, often leading to NaNs. Clipping acts like a safety valve: it preserves the direction of the gradient but limits its magnitude, similar to throttling a car that is accelerating too fast. The technique is especially useful for vanilla RNNs, LSTMs and GRUs trained on long sequences, or when using large learning rates.

## How it works  

Two families dominate practice:

### Value‑based clipping (element‑wise)  

For each gradient component `g_i` we enforce  

```
g_i ← sign(g_i) * min(|g_i|, τ)
```  

where `τ` is a scalar threshold (e.g., 5.0). This caps individual entries but does not control the overall norm. It is simple to implement and works when only a few parameters explode.

### Norm‑based clipping (global)  

Compute the ℓ₂ norm of the whole gradient vector `g` (or of each parameter tensor separately):

```
norm = sqrt( sum_i g_i^2 )
```

If `norm > C` (clipping threshold `C`), rescale all components proportionally:

```
g ← g * (C / norm)
```

The direction `g / norm` is preserved; only the length is limited to `C`. In PyTorch this is `torch.nn.utils.clip_grad_norm_`.  

**Step‑by‑step algorithm (global ℓ₂ clipping):**  

1. Perform a forward pass, compute loss `L`.  
2. Call `loss.backward()` to fill each parameter’s `.grad`.  
3. Gather all gradients into a list `grads = [p.grad for p in model.parameters() if p.grad is not None]`.  
4. Compute total norm: `total_norm = torch.sqrt(sum((g**2).sum() for g in grads))`.  
5. If `total_norm > C`, compute scaling factor `scale = C / total_norm`.  
6. Multiply each gradient in‑place: `g.mul_(scale)`.  
7. Pass the clipped gradients to the optimiser step.

Both methods can be combined: first apply global ℓ₂ clipping, then element‑wise caps for outliers.

## Worked example  

Suppose a single‑layer GRU processes a sequence of length 100. After back‑propagation we obtain the following gradient tensor for the recurrent weight `W_hh` (shape 3 × 3 for illustration):

```python
import torch

grad = torch.tensor([[12.4, -9.1,  3.2],
                     [ 0.5,  7.8, -15.6],
                     [-2.3,  4.1,  0.9]], dtype=torch.float32)
threshold = 5.0          # value‑based cap
norm_thresh = 8.0        # global ℓ₂ cap
```

**Value‑based clipping**

```python
clipped_val = grad.clamp(min=-threshold, max=threshold)
print(clipped_val)
```

Result:

```
tensor([[ 5.0, -5.0,  3.2],
        [ 0.5,  5.0, -5.0],
        [-2.3,  4.1,  0.9]])
```

**Norm‑based clipping**

```python
total_norm = grad.norm(p=2)          # ≈ 23.96
if total_norm > norm_thresh:
    scale = norm_thresh / total_norm # ≈ 0.334
    grad.mul_(scale)
print(grad)
```

Result (scaled uniformly):

```
tensor([[ 4.14, -3.04,  1.07],
        [ 0.17,  2.61, -5.21],
        [-0.77,  1.37,  0.30]])
```

In practice you would apply the global step before the optimiser step; PyTorch’s `clip_grad_norm_` does exactly this.

## When to use it and trade‑offs  

| Situation                               | Preferred clipping | Reasoning |
|----------------------------------------|--------------------|-----------|
| Very long sequences (> 200 steps)      | Global ℓ₂          | Controls overall explosion risk |
| Sparse large spikes in a few parameters| Value‑based        | Caps outliers without shrinking all gradients |
| Mixed‑precision training                | Global ℓ₂ + value  | Prevents overflow in FP16 while keeping direction |
| Small batch size, high variance loss   | Global ℓ₂          | Stabilises optimiser dynamics |
| Memory‑constrained training (gradient checkpointing) | Global ℓ₂ only | Extra per‑tensor ops add overhead; keep it simple |

Trade‑offs: aggressive clipping (`C` too low) can under‑train the model, slowing convergence or causing it to get stuck in flat regions. Too lax clipping fails to prevent overflow. Norm‑based clipping adds a small O(N) pass over all parameters each step, negligible for modern GPUs but noticeable on CPU‑only training.

## Common mistakes  

1. **Clipping before loss.backward()** – gradients are zero at that point; the operation has no effect. Clip *after* the backward pass and *before* `optimizer.step()`.  
2. **Using the same threshold for all layers** – early layers often have smaller gradients; a uniform `C` may over‑clip them. Consider per‑layer thresholds or apply clipping to the whole model only.  
3. **Confusing gradient norm with parameter norm** – clipping should act on the gradient, not on the weight values.  
4. **Neglecting mixed‑precision scaling** – in FP16 the same `C` may be too high because the representable range is smaller; combine with loss‑scaling or use a lower `C`.  
5. **Assuming clipping solves vanishing gradients** – clipping only addresses exploding gradients; vanishing gradients require other tricks such as gated cells, residual connections, or layer normalisation.

## How interviewers test this  

*Typical question*: “Explain gradient clipping for RNNs. When would you use it and how would you implement it in PyTorch?”  

A strong answer should:  

1. Define exploding gradients and why they matter for recurrent depth.  
2. Distinguish value‑based vs norm‑based clipping, giving the key formulas.  
3. Mention the typical thresholds (e.g., ℓ₂ norm 5–10) and the need to place clipping after `loss.backward()`.  
4. Provide a concise code sketch (`torch.nn.utils.clip_grad_norm_`).  
5. Discuss trade‑offs and when clipping is insufficient (e.g., need for gated cells or layer normalisation).  

*Follow‑up probes*:  

- “What happens if you set the clipping threshold too low?” – answer: gradients are uniformly shrunk, slowing learning or causing early stagnation.  
- “How does gradient clipping interact with Adam’s adaptive learning rates?” – answer: clipping limits the raw gradient before Adam’s moment estimates, preserving Adam’s per‑parameter scaling but preventing extreme updates.  
- “Can you combine clipping with gradient checkpointing?” – answer: yes; checkpointing saves memory but does not affect the clipping step, which still runs after the backward pass.

## Frequently asked questions  

### How does clipping differ from gradient penalty regularisation?  
Clipping caps the magnitude of each update, while a gradient penalty adds a term to the loss (e.g., `λ * ||∇_x f(x)||²`) that encourages smoothness. Clipping is a hard bound; penalties are soft constraints.

### Is ℓ₁ norm clipping ever used?  
ℓ₁ clipping (`sum |g_i|`) is rare because it does not preserve direction as cleanly as ℓ₂ and can disproportionately shrink many small components. Research contexts may explore it, but production code favours ℓ₂.

### Does clipping affect the bias term gradients?  
Typically all gradients are clipped together, including biases. Since bias gradients are often smaller, they are rarely the cause of explosion, but they are still scaled proportionally when using global clipping.

### How does gradient clipping interact with learning‑rate schedulers?  
Clipping limits the *effective* step size, so a scheduler that reduces the learning rate may become redundant if the clipping threshold dominates. In practice both are used: the scheduler handles gradual decay, clipping handles occasional spikes.

### Can clipping be applied per‑parameter tensor instead of globally?  
`torch.nn.utils.clip_grad_norm_` clips the total norm of the **set of parameters you pass to it**, not each tensor individually. To clip each tensor separately you must either loop over tensors and call the function on each one, or use `torch.nn.utils.clip_grad_value_` for element‑wise caps. Per‑tensor norm clipping is therefore a manual operation, not a built‑in single call.

---  

*Related concepts*: see [Gradient Vanishing and Exploding Problems](/library/interview-questions/gradient-vanishing-and-exploding-problems/) for the broader context, and [Layer scaling and residual scaling in deep nets](/library/concepts/layer-scaling-residual-scaling/) for alternative stability tricks.
