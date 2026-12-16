---
title: Knowledge distillation for LLM compression
description: Learn how teacher‑student training compresses large language models, the distillation loss, and interview questions on size trade‑offs
track: mlops
updated: 2026-12-13
review: passed
---
Knowledge distillation is a model compression technique where a large, high‑performance teacher model guides a smaller student model to learn similar predictions. The student is trained to minimise a distillation loss that measures the divergence between its outputs and the teacher’s softened logits.  

## Explanation  
The core of distillation is the loss function  
`L_distill = KL(softmax(z_teacher / T), softmax(z_student / T))`  
where `z` are logits and `T` is a temperature that smooths the teacher’s distribution. A higher `T` exposes more information about relative class probabilities, helping the student capture nuanced patterns. The student loss is often a weighted sum of the standard cross‑entropy with the true labels and the distillation loss.  

Distillation allows a student to achieve near‑teacher performance with far fewer parameters, reducing memory usage, inference latency, and energy consumption. It is widely used for deploying LLMs in edge devices or latency‑sensitive services.  

## Example  
Suppose a teacher GPT‑3 model has 175 B parameters and a student GPT‑2 model has 1.5 B.  
```python
import torch, torch.nn.functional as F

T = 5.0
teacher_logits = torch.randn(32, 50257)   # batch size 32, vocab size 50257
student_logits = torch.randn(32, 50257)

loss_kld = F.kl_div(
    F.log_softmax(student_logits / T, dim=-1),
    F.softmax(teacher_logits / T, dim=-1),
    reduction='batchmean'
) * (T ** 2)

loss_ce = F.cross_entropy(student_logits, torch.randint(0, 50257, (32,)))

loss = 0.7 * loss_ce + 0.3 * loss_kld
```
After training, the student runs faster on the same hardware while maintaining a high percentage of the teacher’s perplexity.  

## Why it matters in interviews  
Interviewers often ask how to reduce model size without sacrificing accuracy. Distillation demonstrates understanding of knowledge transfer, loss design, and practical deployment constraints. Candidates should discuss temperature choice, loss weighting, and evaluation metrics.  

## Related terms  
- **Model pruning** – removing redundant weights to shrink a model.  
- **Quantisation** – reducing precision of weights/activations for speed and size.  
- **Knowledge transfer** – general term for teacher‑student or transfer‑learning setups.  
- **Weight sharing** – reusing parameters across layers to cut parameters.  
- **Layer freezing** – keeping early layers unchanged during fine‑tuning.  

## Frequently asked questions  
### What is the role of temperature in distillation?  
Temperature smooths the teacher’s output distribution, revealing relative class probabilities. A higher `T` makes the loss focus on softer targets, encouraging the student to learn fine‑grained distinctions.  

### How do you choose the loss weighting between cross‑entropy and KL divergence?  
Typical practice is to start with a 1:1 ratio and adjust based on validation performance. If the student lags on hard examples, increase the KL weight; if it overfits, reduce it.  

### Can distillation be combined with pruning or quantisation?  
Yes. A common pipeline is to first distill to a smaller network, then prune or quantise the student for further compression, often yielding cumulative benefits.
