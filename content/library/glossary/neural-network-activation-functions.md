---
title: Neural network activation functions
description: Learn key neural network activation functions, their gradients, interview relevance, and practical examples in 350‑600 words.
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Activation functions transform a neuron's weighted sum into an output that feeds the next layer. They introduce non‑linearity, allowing networks to model complex patterns.  

## Explanation  
ReLU(x) = max(0, x) is the most common hidden‑layer activation. Its derivative is 1 for x > 0 and 0 for x ≤ 0, which keeps gradients flowing for positive activations but can cause “dying ReLU” when many weights push inputs negative.  
Leaky ReLU adds a small slope for negative x: f(x)=x if x>0 else αx, with α≈0.01, mitigating the dying problem.  
Sigmoid(x)=1/(1+exp(−x)) squashes inputs to (0, 1). Its derivative is sigmoid(x)·(1−sigmoid(x)), which becomes very small for large |x|, leading to vanishing gradients.  
Tanh(x)=(exp(x)−exp(−x))/(exp(x)+exp(−x)) outputs (−1, 1) and has derivative 1−tanh²(x); it is zero‑mean, helping optimisation.  
Softmax(z)_i = exp(z_i)/∑_j exp(z_j) converts a vector into a probability distribution over classes, used in the final layer of multi‑class classifiers. Its Jacobian is diagonal minus outer product, enabling efficient gradient computation with cross‑entropy loss.  

## Example  
```python
import numpy as np

x = np.array([-2.0, 0.5, 3.0])

# ReLU
relu = np.maximum(0, x)          # [0., 0.5, 3.]

# Leaky ReLU (α=0.1)
leaky = np.where(x>0, x, 0.1*x)   # [ -0.2, 0.5, 3.]

# Sigmoid
sig = 1/(1+np.exp(-x))           # [0.119, 0.622, 0.953]

# Tanh
tanh = np.tanh(x)                # [-0.964, 0.462, 0.995]

# Softmax
z = np.array([2.0, 1.0, 0.1])
soft = np.exp(z)/np.exp(z).sum() # [0.659, 0.242, 0.099]
```  

## Why it matters in interviews  
Interviewers often ask to implement or derive gradients for these functions, testing understanding of back‑propagation. Knowing the trade‑offs—ReLU’s speed vs. dying ReLU, sigmoid’s saturation vs. probabilistic output—helps justify architecture choices. Softmax is essential for classification tasks; linking it to cross‑entropy loss demonstrates end‑to‑end knowledge.  

## Related terms  
- **Dropout** – regularisation that randomly zeroes activations during training.  
- **Batch Normalisation** – normalises layer inputs to stabilise training.  
- **Weight decay** – L2 regularisation applied to weights.  
- **Gradient clipping** – limits gradient magnitude to prevent exploding gradients.  
- **Vanishing/exploding gradients** – optimisation pitfalls linked to activation choice.  

## Frequently asked questions  
### What causes ReLU units to die?  
When a neuron's weights and biases produce negative pre‑activations for all training samples, the ReLU output is always zero, and its gradient is zero, so the unit stops learning.  

### Why use softmax instead of sigmoid for multi‑class problems?  
Softmax outputs a probability distribution that sums to one, ensuring mutually exclusive class predictions, whereas sigmoid treats each class independently, suitable for multi‑label settings.  

### How does Leaky ReLU improve training stability?  
By allowing a small, non‑zero gradient for negative inputs, it keeps neurons active and mitigates the dying ReLU problem, especially in deep networks.
