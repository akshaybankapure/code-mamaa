---
title: Knowledge distillation and teacher‑student training
description: Learn how knowledge distillation trains a student model to mimic a teacher, the loss formulation, a PyTorch demo, and its interview relevance
track: deep-learning
updated: 2026-12-10
review: passed
---
Knowledge distillation is a model compression technique where a smaller student network is trained to reproduce the output distribution of a larger teacher network. The student learns from both the hard labels and the soft logits produced by the teacher, allowing it to capture richer knowledge than the original labels alone.  

## Explanation  
The core of distillation is the distillation loss, typically a weighted sum of the standard cross‑entropy with the true labels and a Kullback‑Leibler (KL) divergence between the teacher’s softened logits and the student’s logits:  
`L = (1 - λ) * CE(y_true, y_student) + λ * KL(softmax(z_teacher / T), softmax(z_student / T))`  
Here `T` is a temperature hyperparameter that smooths the teacher’s output distribution, and `λ` balances the two terms. A higher `T` exposes more subtle class relationships, which the student can exploit.  

The KL term encourages the student to match the teacher’s soft predictions, effectively transferring knowledge about inter‑class similarities. The cross‑entropy term ensures the student still learns to classify correctly on the training data.  

## Example  
```python
import torch, torch.nn as nn, torch.nn.functional as F

teacher = nn.Sequential(nn.Linear(10, 50), nn.ReLU(), nn.Linear(50, 5))
student = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))

x = torch.randn(32, 10)
y_true = torch.randint(0, 5, (32,))

T = 4.0
lam = 0.7

with torch.no_grad():
    teacher_logits = teacher(x)

student_logits = student(x)

ce_loss = F.cross_entropy(student_logits, y_true)
kl_loss = F.kl_div(
    F.log_softmax(student_logits / T, dim=1),
    F.softmax(teacher_logits / T, dim=1),
    reduction='batchmean'
) * T * T

loss = (1 - lam) * ce_loss + lam * kl_loss
loss.backward()
```  
Running this script trains the student to approximate the teacher’s output while still fitting the true labels.  

## Why it matters in interviews  
Interviewers often ask how to deploy large models on edge devices; knowledge distillation is a standard answer. Understanding the loss formulation and the role of temperature demonstrates depth in model compression. Demonstrating a small code example shows practical implementation skills.  

## Related terms  
- **Model pruning** – removes redundant weights after training.  
- **Quantisation** – reduces precision of weights and activations.  
- **Transfer learning** – fine‑tunes a pre‑trained model on new data.  
- **Teacher‑student training** – same as distillation but emphasises the two‑model setup.  
- **Label smoothing** – softens hard labels to regularise training.  
- **Self‑supervised pretraining** – learns representations without labels.  

### Frequently asked questions  
#### What is the effect of a high temperature in distillation?  
A high temperature smooths the teacher’s output, revealing class similarities that a hard label cannot express. It can improve student generalisation but may require more training epochs.  

#### Can distillation be used with unsupervised teachers?  
Yes, if the teacher outputs a useful distribution (e.g., from a contrastive or self‑supervised model), the student can learn to mimic that distribution, often improving downstream task performance.  

#### How does distillation differ from fine‑tuning?  
Fine‑tuning adapts a pre‑trained model to new data, whereas distillation transfers knowledge from a larger model to a smaller one, typically without changing the task or dataset.
