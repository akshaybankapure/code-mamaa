---
title: Robustness metrics for adversarial image attacks
description: Learn how perturbation norms, attack success rates and robustness curves quantify adversarial image attack resilience in ML systems.
track: ml-system-design
updated: 2026-12-13
review: passed
---
Robustness metrics for adversarial image attacks measure how well a vision model resists carefully crafted input perturbations that aim to change its predictions. They quantify the trade‑off between perturbation size and attack success, and are expressed as curves or thresholds over chosen norms.  

## Explanation  
Adversarial attacks add a perturbation δ to an input x such that the model’s prediction changes: f(x+δ) ≠ f(x). The magnitude of δ is bounded by a norm ‖δ‖_p ≤ ε, where p ∈ {∞, 2, 1} denotes the L∞, L2 or L1 norm. The **attack success rate (ASR)** is the fraction of samples for which the attack succeeds under a fixed ε.  
A **robustness curve** plots ASR against ε, often for multiple norms. The area under this curve (AUASR) or the ε at which ASR reaches a target (e.g. 50 %) are common summary statistics.  

## Example  
Suppose a ResNet‑50 classifies 1000 ImageNet images. An L∞ attack with ε=8/255 succeeds on 650 images (ASR = 65 %). For ε=4/255 the ASR drops to 30 %. A small code snippet using PyTorch and the `torchattacks` library:

```python
import torchattacks
from torchvision import models, datasets, transforms

model = models.resnet50(pretrained=True).eval()
loader = torch.utils.data.DataLoader(
    datasets.ImageNet('data/val', transform=transforms.ToTensor()), batch_size=32)

atk = torchattacks.PGD(model, eps=8/255, alpha=2/255, steps=40)
for imgs, labels in loader:
    adv = atk(imgs, labels)
    # compute predictions and ASR
```

The resulting ASR curve shows how robustness degrades as ε increases.  

## Why it matters in interviews  
Interviewers ask about robustness metrics to assess your understanding of security‑critical evaluation, your ability to interpret attack success curves, and your knowledge of norm‑specific attack behaviour. Demonstrating how to compute and report ASR and robustness curves shows competence in adversarial testing pipelines.  

## Related terms  
- **Perturbation norm** – the mathematical bound on attack magnitude (L∞, L2, L1).  
- **Attack success rate** – proportion of inputs misclassified under a given ε.  
- **Robustness curve** – plot of ASR versus ε for one or more norms.  
- **Certified robustness** – guarantees that no perturbation within a norm ball can change the prediction.  
- **Adversarial training** – technique to improve robustness by including adversarial examples during training.  
- **Gradient masking** – a flawed defence that reduces gradient visibility but does not improve true robustness.  

## Frequently asked questions  
### What is the difference between L∞ and L2 norms in practice?  
L∞ limits the maximum pixel change, leading to visually subtle but widespread perturbations. L2 limits the overall energy, allowing larger changes in fewer pixels. Attack effectiveness varies with the model and dataset.  

### How do I choose ε for a robustness curve?  
Select a range that spans from imperceptible perturbations (ε≈1/255) to visibly noticeable ones (ε≈16/255). The curve should capture the transition from low to high ASR.  

### Can robustness curves be compared across models?  
Yes, but only if the same dataset, attack method, and norm are used. Differences in preprocessing or model architecture can shift the curve, so standardised benchmarks are essential.
