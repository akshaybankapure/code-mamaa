---
title: Backpropagation mechanics and loss gradients
description: Learn how backpropagation applies the chain rule, updates weights, and derives loss gradients, with examples and interview relevance
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Backpropagation is the algorithm that propagates output errors backward through a neural network to compute gradients of the loss with respect to each weight. It enables efficient optimisation via gradient‑based methods such as stochastic gradient descent.  

## Explanation  
Backpropagation relies on the chain rule: for a weight `w_ij` connecting neuron `i` to `j`, the gradient of the loss `L` is  
`∂L/∂w_ij = δ_j * a_i`  
where `a_i` is the activation of neuron `i` and `δ_j` is the error signal at neuron `j`. The error signal is computed recursively:  
`δ_j = σ'(z_j) * Σ_k w_jk * δ_k`  
with `σ'` the derivative of the activation function and `z_j` the weighted input to neuron `j`.  

Weight updates follow a gradient‑descent step:  
`w_ij^(t+1) = w_ij^(t) - η * ∂L/∂w_ij`  
where `η` is the learning rate. Regularisation terms (e.g., L2) add `λ * w_ij` to the gradient, linking to [L1 vs L2 regularization](/library/compare/l1-vs-l2-regularization/).  

## Example  
Consider a single hidden neuron `h` with weight `w` to output `y`.  
Inputs: `x=2`, target `t=1`.  
Forward pass:  
`z = w * x = 0.5 * 2 = 1.0`  
`a = tanh(z) ≈ 0.7615`  
Loss (MSE): `L = 0.5 * (t - a)^2 ≈ 0.0284`.  

Backward pass:  
`δ = (a - t) * (1 - a^2) ≈ -0.100`.  
Gradient: `∂L/∂w = δ * x ≈ -0.200`.  
Update with `η=0.1`: `w_new = 0.5 - 0.1*(-0.200) = 0.52`.  

```python
import numpy as np
x, w, t = 2.0, 0.5, 1.0
z = w * x
a = np.tanh(z)
L = 0.5 * (t - a)**2
delta = (a - t) * (1 - a**2)
grad = delta * x
w_new = w - 0.1 * grad
print(w_new)  # 0.52
```  

## Why it matters in interviews  
Interviewers often ask candidates to derive the backpropagation equations for simple networks to test understanding of the chain rule and gradient flow. They may also probe how weight updates change with different regularisation or optimisation variants, linking to [Gradient descent variants and convergence](/library/concepts/gradient-descent-variants-convergence/).  

## Related terms  
- **Chain rule** – fundamental calculus rule for composing derivatives.  
- **Gradient descent** – optimisation method that uses gradients to update parameters.  
- **Loss function** – scalar measure of prediction error.  
- **Regularisation** – technique to prevent overfitting by adding penalty terms.  
- **Vanishing/exploding gradients** – optimisation pitfalls affecting deep nets.  
- **Learning rate schedule** – strategy for adjusting `η` during training.  

## Frequently asked questions  
### What is the difference between backpropagation and forward propagation?  
Forward propagation computes activations from inputs to outputs; backpropagation computes gradients of the loss with respect to weights by propagating errors backward.  

### How does backpropagation handle non‑differentiable activations?  
Non‑differentiable points are handled by sub‑gradients or approximations; in practice, activations like ReLU are treated as having zero derivative at zero.  

### Can backpropagation be used with non‑neural models?  
Backpropagation is specific to differentiable computational graphs; for models like decision trees, alternative optimisation methods are used.
