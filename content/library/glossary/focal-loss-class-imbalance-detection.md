---
title: Focal loss for class‑imbalanced detection
description: Learn the focal loss definition, its impact on hard examples, a concise implementation, and why it matters for ML interview questions
track: deep-learning
updated: 2026-12-10
review: passed
---
Focal loss modifies the standard cross‑entropy to down‑weight easy examples and focus training on hard, misclassified samples. It introduces a modulating factor \((1 - p_t)^\gamma\) where \(p_t\) is the model’s estimated probability for the true class and \(\gamma\) controls the strength of the focus.  

## Explanation  
Focal loss for a single sample is  
`FL(p_t) = -α * (1 - p_t)^γ * log(p_t)`  
where \(α\) balances class weights and \(\gamma\) (typically 2) reduces the loss contribution of well‑classified examples. When \(p_t\) is close to 1, the modulating factor approaches 0, shrinking the gradient. For hard examples with low \(p_t\), the factor remains near 1, preserving a large gradient.  

The loss is summed over all classes in a multi‑class setting, often combined with the standard cross‑entropy term. It is especially useful in object detection tasks like RetinaNet, where foreground pixels are far fewer than background pixels.  

## Example  
```python
import torch
import torch.nn.functional as F

def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    probs = F.softmax(logits, dim=1)
    pt = probs.gather(1, targets.unsqueeze(1))
    loss = -alpha * (1 - pt) ** gamma * torch.log(pt + 1e-8)
    return loss.mean()

# logits: [batch, num_classes], targets: [batch]
logits = torch.tensor([[2.0, 0.5, 0.1], [0.3, 1.2, 0.4]])
targets = torch.tensor([0, 1])
print(focal_loss(logits, targets))
```  
With `γ=2`, the correctly predicted first sample (high `p_t`) receives a small loss, while the second sample (lower `p_t`) contributes more to the gradient.  

## Why it matters in interviews  
Interviewers ask about handling class imbalance because many real‑world datasets are skewed. Understanding focal loss shows you can design losses that adapt to sample difficulty. It also demonstrates knowledge of gradient scaling and how to control learning dynamics without changing the model architecture.  

## Related terms  
- **Cross‑entropy loss** – baseline classification loss without modulating factor.  
- **Class‑weighting** – static rebalancing by scaling loss per class.  
- **Hard example mining** – selecting difficult samples during training.  
- **Label smoothing** – softening target labels to reduce overconfidence.  
- **Focal Tversky loss** – extension of focal loss for segmentation tasks.  

## Frequently asked questions  
### What happens if γ is set to 0?  
`γ=0` removes the modulating factor, reducing focal loss to weighted cross‑entropy.  

### Can focal loss be used with sigmoid outputs?  
Yes, by applying the same formula to each binary classification task or using a binary focal loss variant.  

### Does focal loss require a separate validation metric?  
Not necessarily; you can still monitor standard metrics like mAP or F1, but focal loss itself focuses training rather than evaluation.
