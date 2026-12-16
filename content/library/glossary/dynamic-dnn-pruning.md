---
title: Dynamic neural network pruning during inference
description: Learn how dynamic neural network pruning removes neurons during inference based on activation thresholds to cut latency while preserving accuracy, with code...
track: ml-system-design
updated: 2026-12-13
review: passed
---
Dynamic neural network pruning during inference refers to the on‑the‑fly removal of neurons or channels from a neural network when their activations fall below a predefined threshold, reducing computational load without a full retraining step.  

## Explanation  
Dynamic pruning adapts the model’s structure per input. For each layer, a pruning mask `m_i` is computed as  
`m_i = 1 if |a_i| > τ else 0`,  
where `a_i` is the activation of neuron `i` and `τ` is the threshold. The forward pass then multiplies the weight matrix by the mask, effectively skipping matrix–vector multiplications for inactive neurons. This technique is orthogonal to static pruning or quantisation and can be combined with [Model Compression via Structured Pruning](/library/concepts/model-compression-structured-pruning/) for further gains.  

The main trade‑off is between latency reduction and potential accuracy loss. If `τ` is too high, many neurons are dropped, leading to a sparse computation graph and lower FLOPs, but the model may under‑fit the current input. Conversely, a low `τ` keeps most neurons active, preserving accuracy but offering little speedup. Empirical studies have reported that per‑layer adaptive thresholds can reduce FLOPs by a significant amount while maintaining accuracy, though the exact figures vary across models.  

## Example  
Consider a fully connected layer with 4 neurons and weights `W ∈ ℝ^{4×4}`. For an input `x`, activations are `a = W x`.  
```python
import numpy as np
W = np.array([[0.2, 0.5, -0.3, 0.1],
              [0.4, -0.1, 0.2, 0.3],
              [-0.2, 0.3, 0.5, -0.4],
              [0.1, -0.3, 0.4, 0.2]])
x = np.array([1.0, 0.5, -0.5, 0.2])
a = W @ x
tau = 0.15
mask = (np.abs(a) > tau).astype(int)
pruned_W = W * mask[:, None]   # zero out rows of inactive neurons
output = pruned_W @ x
```
If `a = [0.3, 0.05, 0.4, -0.02]`, neurons 2 and 4 are dropped, halving the number of active multiplications.  

## Why it matters in interviews  
Interviewers often probe candidates on latency optimisation and model scaling. Demonstrating knowledge of dynamic pruning shows an understanding of runtime efficiency, sparse computation, and the balance between performance and speed. It also indicates familiarity with recent research on adaptive inference, which is increasingly relevant for deploying large language models in production.  

## Related terms  
- **Static pruning** – removing weights or neurons before inference, usually via magnitude or importance criteria.  
- **Quantised inference** – reducing numerical precision to speed up computation, e.g. 8‑bit inference.  
- **Structured pruning** – removing entire channels or blocks, often used for hardware acceleration.  
- **Sparse transformer architectures** – applying sparsity to attention patterns to reduce complexity.  
- **Model serving latency optimisation** – broader set of techniques including batching, model parallelism, and pruning.  

### Frequently asked questions  
#### What is the impact of dynamic pruning on GPU utilisation?  
Dynamic pruning reduces the number of active operations, which can lead to lower GPU utilisation if the sparsity pattern is irregular. Modern GPUs handle sparse tensors better with libraries like cuSPARSE, but the benefit depends on the sparsity level and kernel support.  

#### Can dynamic pruning be combined with knowledge distillation?  
Yes. A teacher model can guide the pruning policy by providing soft targets, ensuring that the pruned network maintains performance on difficult examples while still benefiting from reduced computation.  

#### How do you choose the threshold τ at runtime?  
Common strategies include a fixed percentile of activations per layer, a global threshold learned during calibration, or a dynamic schedule that adapts τ based on observed latency or accuracy metrics during deployment.
