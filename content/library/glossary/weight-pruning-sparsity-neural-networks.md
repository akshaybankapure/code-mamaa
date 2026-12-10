---
title: Weight pruning and sparsity in neural networks
description: Learn the difference between magnitude‑based and structured pruning, see a toy fully‑connected layer example, and why pruning skills matter in ML interviews.
track: deep-learning
updated: 2026-12-10
review: passed
---
Weight pruning and sparsity in neural networks  
Weight pruning removes individual connections or groups of connections from a trained model to reduce memory and compute. Magnitude‑based pruning deletes weights with the smallest absolute value, whereas structured pruning removes entire neurons, channels or filters, preserving regularity for hardware acceleration.  

## Explanation  
Magnitude‑based pruning ranks each weight `w_ij` by `abs(w_ij)` and zeros out the smallest fraction, typically 20‑80 %. The sparsity pattern is irregular, which can be exploited by sparse matrix libraries but may not map well to SIMD hardware.  
Structured pruning removes a whole dimension, e.g. all outgoing weights of a neuron `i` or all filters in a convolutional layer. The resulting model has a smaller dense shape, enabling standard matrix multiplication and lower memory bandwidth.  

## Example  
Consider a 3‑layer fully‑connected network:  
- Input `x ∈ R^4`  
- Hidden layer `h = σ(W_1 x + b_1)`, `W_1 ∈ R^{3×4}`  
- Output `y = W_2 h + b_2`, `W_2 ∈ R^{2×3}`  

```python
import numpy as np
W1 = np.array([[0.1, -0.4, 0.3, 0.0],
               [0.5,  0.2, -0.1, 0.3],
               [-0.2, 0.0,  0.4, -0.5]])
# magnitude‑based pruning: zero out 2 smallest abs weights
mask = np.abs(W1) > 0.2
W1_pruned = W1 * mask

# Define W2 for the example
W2 = np.array([[0.2, -0.3, 0.1],
               [0.4,  0.0, -0.2]])

# For structured pruning, remove neuron 3 (row 2 of W1) and corresponding column of W2
W1_struct = np.delete(W1, 2, axis=0)          # remove row 2
W2_struct = np.delete(W2, 2, axis=1)          # remove column 2
```  

## Why it matters in interviews  
Interviewers test pruning knowledge to gauge understanding of model compression, inference optimisation and the trade‑offs between sparsity and latency. Ability to explain the impact of irregular vs regular sparsity on hardware demonstrates depth.  

## Related terms  
- **Pruning schedule** – the plan for gradually increasing sparsity during fine‑tuning.  
- **Lottery ticket hypothesis** – finding a sparse subnetwork that trains as well as the full model.  
- **Sparse matrix multiplication** – specialised kernels for irregular sparsity patterns.  
- **Quantisation** – reducing weight precision to further shrink model size.  
- **Knowledge distillation** – training a smaller model to mimic a larger one.  

## Frequently asked questions  
### What is the difference between unstructured and structured pruning?  
Unstructured pruning removes individual weights, creating irregular sparsity; structured pruning removes whole units (neurons, channels), keeping the model dense but smaller.  

### How does pruning affect model accuracy?  
If pruning is too aggressive or done without fine‑tuning, accuracy drops. Gradual pruning with retraining usually preserves performance up to 80‑90 % sparsity.  

### Can pruning be combined with other compression techniques?  
Yes, pruning is often paired with quantisation or knowledge distillation to maximise size reduction while maintaining speed and accuracy.
