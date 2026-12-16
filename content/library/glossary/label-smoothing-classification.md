---
title: Label smoothing for classification models
description: Learn how label smoothing modifies target distributions, its effect on softmax outputs, a minimal code example, and interview relevance
track: deep-learning
updated: 2026-12-10
review: passed
---
Label smoothing replaces one‑hot targets with a softened distribution, reducing over‑confident predictions and improving calibration.  
## Explanation  
Label smoothing adjusts the target probability vector `y_true` for a class `c` from `1` to `1‑ε` and distributes the remaining `ε` uniformly over the other classes. For a classification problem with `K` classes, the smoothed target for class `k` is  

`y_k = 1‑ε` if `k==c`, else `ε/(K‑1)`.  

The cross‑entropy loss then becomes  

`L = -∑_k y_k log(p_k)`  

where `p_k` are the softmax outputs. By preventing the model from assigning probability 1 to any class, the gradients remain bounded, which stabilises training and yields softer, better calibrated probability estimates.  
## Example  
```python
import torch
import torch.nn.functional as F

K, eps = 5, 0.1
y_true = torch.tensor([1,0,0,0,0], dtype=torch.float32)  # one‑hot
y_smoothed = y_true * (1-eps) + eps / (K-1)

logits = torch.randn(1, K, requires_grad=True)
log_probs = F.log_softmax(logits, dim=1)
loss = -torch.sum(y_smoothed * log_probs, dim=1).mean()
loss.backward()
```
With `eps=0.1`, the target for the true class becomes `0.9` and each other class `0.025`. The resulting loss pushes the softmax outputs away from extremes, improving calibration on a validation set.  
## Why it matters in interviews  
Interviewers often ask how to mitigate over‑confidence in classification models. Label smoothing is a concise, widely used technique that demonstrates understanding of loss design and calibration. It also shows awareness of how target distributions influence gradient dynamics.  
## Related terms  
- **Cross‑entropy loss** – standard loss for classification, uses one‑hot targets.  
- **Temperature scaling** – post‑training calibration by adjusting softmax temperature.  
- **Knowledge distillation** – uses softened teacher logits as targets for a student.  
- **Label noise** – random corruption of labels; differs from intentional smoothing.  
- **Class‑balanced loss** – reweights classes to handle imbalance, not smoothing.  
- **Confidence penalty** – adds an entropy term to the loss to discourage certainty.  
## Frequently asked questions  
### What happens if ε is set too high?  
A large ε pushes targets toward uniform, weakening the signal for the true class and can hurt accuracy. Typical values are 0.05–0.1.  
### Can label smoothing be combined with other regularisers?  
Yes. It is orthogonal to dropout, weight decay, or batch normalisation; combining them often yields further robustness.  
### Is label smoothing useful for multi‑label classification?  
For multi‑label tasks, smoothing is applied per label independently, but the benefit is less pronounced because the model already outputs probabilities per class.
