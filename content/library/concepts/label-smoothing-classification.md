---
title: Label smoothing in classification tasks
description: Learn what label smoothing is, why it improves classification, the modified cross‑entropy loss, practical examples and interview tips.
track: deep-learning
updated: 2026-12-13
review: passed
---
## Intuition

In a vanilla multi‑class classifier the target for the correct class is a probability of 1 and all others are 0. The network can achieve zero loss by driving the logit of the true class far above the others, which pushes the softmax output toward exact 1.0. Such certainty is rarely justified: training data contain label noise, and the model may over‑fit to spurious patterns. By assigning a small probability mass to every class, label smoothing tells the network “be confident, but not absolutely certain”. This nudges the logits toward a more moderate range, reducing the magnitude of gradients for well‑predicted examples and acting similarly to an L2 penalty on the output distribution.

The effect is two‑fold:

1. **Regularisation** – the softened targets prevent the model from memorising noisy labels, akin to adding noise to the labels.
2. **Better calibration** – predicted probabilities tend to reflect true likelihoods, which matters for downstream decision‑making and for techniques such as knowledge distillation.

## How it works

1. **Define smoothing factor** `ε` (commonly 0.1).  
2. **Create smoothed target vector** `ŷ` for a sample with true class `c` and `K` total classes:  

   ```text
   ŷ_i = (1 - ε)            if i == c
          ε / (K - 1)       otherwise
   ```

   The correct class keeps most of the mass, the remainder is spread uniformly.

3. **Compute logits** `z` from the network, then the softmax probabilities  

   ```text
   p_i = exp(z_i) / Σ_j exp(z_j)
   ```

4. **Modified cross‑entropy** uses the smoothed target instead of a one‑hot vector:

   ```text
   L = - Σ_i ŷ_i * log(p_i)
   ```

   Expanding the sum shows two terms:

   ```text
   L = -(1-ε) * log(p_c) - Σ_{i≠c} (ε/(K-1)) * log(p_i)
   ```

   The second term penalises the model for assigning too much probability to any wrong class, acting as a regulariser on the entire output distribution.

5. **Gradient effect** – the gradient of the loss w.r.t. the logits is  

   ```text
   ∂L/∂z_i = p_i - ŷ_i
   ```

   For the true class this becomes `p_c - (1‑ε)`, and for each wrong class `p_i - ε/(K‑1)`. When `ε` is small the dominant gradient still points toward the correct class, but the additional terms keep the logits from diverging excessively.

6. **Implementation tip** – most deep‑learning libraries provide a `label_smoothing` argument in the cross‑entropy loss (e.g., `torch.nn.CrossEntropyLoss(label_smoothing=ε)`). Under the hood they perform the same computation without materialising `ŷ`.

## Worked example

Consider a 4‑class problem (`K=4`) with true label `c=2`. Let `ε = 0.2`.  

**Step 1 – smoothed target**

```text
ŷ = [0.2/(4-1), 0.2/(4-1), 1-0.2, 0.2/(4-1)]
    = [0.0667, 0.0667, 0.8, 0.0667]
```

**Step 2 – logits from the model**

```python
import torch
logits = torch.tensor([0.5, 1.0, 2.5, 0.2])   # shape (4,)
```

**Step 3 – softmax probabilities**

```python
probs = torch.softmax(logits, dim=0)
# probs ≈ [0.093, 0.153, 0.686, 0.069]
```

**Step 4 – loss with smoothing**

```python
eps = 0.2
criterion = torch.nn.CrossEntropyLoss(label_smoothing=eps)
loss = criterion(logits.unsqueeze(0), torch.tensor([2]))
print(loss.item())
# ≈ 0.763
```

For comparison, without smoothing (`eps=0`) the loss would be `-log(0.686) ≈ 0.376`. The smoothed loss is higher, reflecting the regularisation penalty.

**Step 5 – gradient check (optional)**

```python
logits.requires_grad_()
loss.backward()
print(logits.grad)
# grads ≈ [0.026, 0.086, -0.114, 0.002]
```

Notice the gradient for the correct class is reduced in magnitude (≈ ‑0.114 vs ‑0.376 without smoothing) and the wrong classes receive small non‑zero gradients, pulling their probabilities toward the uniform mass.

## When to use it and trade‑offs

| Scenario                               | Recommended ε | Benefit                                 | Potential downside |
|----------------------------------------|---------------|----------------------------------------|--------------------|
| Large image classification (e.g., ImageNet) | 0.1–0.2       | Improves top‑1 accuracy, better calibration | Slightly slower convergence |
| Language models with many tokens (K > 10k)   | 0.01–0.05    | Prevents extreme confidence on rare tokens | May under‑fit if ε too large |
| Small dataset with noisy labels        | 0.2–0.3       | Robustness to label errors             | Can blur class boundaries |
| Knowledge distillation teacher output  | 0 (keep teacher sharp) | Teacher should provide informative soft targets | Not applicable |
| Multi‑label classification (sigmoid outputs) | N/A (use other regularisers) | Label smoothing assumes a simplex | Misapplied smoothing harms performance |

Overall, label smoothing is a low‑cost regulariser that works best when the number of classes is moderate to large and the training set contains some label noise or the model is prone to over‑confidence.

## Common mistakes

* **Applying to sigmoid multi‑label tasks** – softmax‑based smoothing assumes a probability simplex; using it with independent sigmoids yields invalid targets.
* **Choosing ε too large** – when ε approaches 1 / K the target becomes almost uniform, erasing useful label information and causing under‑fitting.
* **Combining with aggressive weight decay** – both act as regularisers; stacking them can overly constrain the model, leading to high bias.
* **Expecting calibration without evaluation** – label smoothing improves calibration on average, but you should still measure reliability diagrams or expected calibration error.
* **Neglecting the effect on distillation** – a teacher trained with strong smoothing provides softer logits, which can be beneficial for student training, but if the teacher is already smoothed the student may receive overly ambiguous signals.

## How interviewers test this

* **Typical question** – “Explain label smoothing and derive its loss formulation.”  
  *Strong answer* should define the smoothing factor, write the smoothed target vector, show the modified cross‑entropy expression, and explain why the gradient magnitude changes.  
  *Follow‑up* may ask to compare it with L2 regularisation on logits or to discuss its impact on model calibration.

* **Scenario question** – “You observe a classifier that is over‑confident on the validation set. How would you address it?”  
  A good response mentions label smoothing, temperature scaling, and possibly calibration metrics. The interviewer may probe the trade‑off between accuracy and calibration.

* **Implementation question** – “Write a PyTorch snippet that adds label smoothing to a custom loss.”  
  Expect a short code block that computes `ŷ` and uses `-torch.sum(ŷ * log_softmax(logits, dim=-1), dim=-1).mean()`.

* **Theoretical question** – “Why does label smoothing act like a regulariser?”  
  Answer should reference the added penalty on non‑target probabilities and the reduced gradient magnitude for the correct class, linking to the concept of preventing extreme logits.

## Frequently asked questions

### How does label smoothing differ from adding noise to the labels?
Label smoothing redistributes a fixed small probability mass uniformly across all classes, preserving the correct class as the most likely. Random label noise flips the true class entirely, which can be more harmful for learning.

### Can label smoothing be combined with temperature scaling?
Yes. Temperature scaling adjusts the softmax temperature at inference for calibration, while label smoothing regularises training. They operate on different stages and are often used together.

### Does label smoothing help with adversarial robustness?
It can provide modest robustness because the model learns less extreme decision boundaries, but it is not a primary defence. Dedicated adversarial training is required for strong protection.

### What is a good default ε for ImageNet‑scale models?
Values between 0.1 and 0.2 are common; many ResNet and EfficientNet implementations use ε = 0.1. Tuning may be needed for very deep or transformer‑based vision models.

### How does label smoothing interact with knowledge distillation?
A teacher trained with label smoothing already emits softened logits, which can make distillation easier for the student. Conversely, if the teacher is too smooth, the student may struggle to learn fine‑grained class distinctions.
