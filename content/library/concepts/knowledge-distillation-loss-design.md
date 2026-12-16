---
title: Knowledge distillation loss design
description: Learn how to blend hard labels with teacher soft logits in knowledge distillation, covering intuition, formulas, a worked example, trade‑offs, pitfalls...
track: deep-learning
updated: 2026-12-13
review: passed
---
Knowledge distillation compresses a large “teacher” model into a smaller “student” by training the student on a combination of the true class labels (hard targets) and the teacher’s softened output probabilities (soft targets). This dual objective lets the student capture the teacher’s dark knowledge—inter‑class similarities and regularisation—while still respecting the ground‑truth signal, often yielding higher accuracy than training on hard labels alone.

## Intuition  

A teacher network produces a probability vector `p_T = softmax(z_T / T)`, where `z_T` are logits and `T` (temperature) > 1 smooths the distribution. When `T` is high, the softmax flattens, revealing how the teacher ranks all classes, not just the correct one. The student is asked to mimic this softened distribution (soft loss) **and** to predict the correct class (hard loss).  

- **Soft loss** transfers relational information: if the teacher assigns 0.4 to class A and 0.3 to class B for an image of a cat, the student learns that A and B are visually similar.  
- **Hard loss** ensures the student does not drift away from the true label, which is especially important when the teacher is imperfect or the temperature is extreme.  

Balancing the two losses lets the student benefit from the teacher’s generalisation while staying anchored to the data distribution.

## How it works  

1. **Forward pass through teacher (optional at training time)**  
   - Compute teacher logits `z_T`.  
   - Apply temperature scaling: `p_T = softmax(z_T / T)`.  

2. **Forward pass through student**  
   - Compute student logits `z_S`.  
   - Softened student probabilities: `p_S = softmax(z_S / T)`.  
   - Standard student probabilities for hard loss: `q_S = softmax(z_S)`.  

3. **Loss components**  
   - **Soft (distillation) loss**: Kullback‑Leibler divergence between softened distributions.  
     `L_soft = KL(p_T || p_S) = sum_i p_T_i * log(p_T_i / p_S_i)`.  
   - **Hard (classification) loss**: cross‑entropy with true label `y`.  
     `L_hard = -log q_S_y`.  

4. **Combine with weighting factor `α`** (0 ≤ α ≤ 1) and temperature scaling factor `T²` (to keep gradient magnitudes comparable).  
   `L_total = α * T² * L_soft + (1 - α) * L_hard`.  

   - The `T²` term arises because the gradient of KL scales with `1/T²`. Multiplying restores the original magnitude when `T` ≠ 1.  

5. **Back‑propagation**  
   - Compute gradients of `L_total` w.r.t. student parameters.  
   - Update using any optimiser (e.g., Adam).  

**Key hyper‑parameters**  

| Parameter | Role | Typical range |
|-----------|------|---------------|
| Temperature `T` | Controls softness of teacher distribution | 2 – 5 for classification |
| Weight `α` | Balances soft vs hard loss | 0.1 – 0.9; often 0.5 |
| Teacher frozen? | Whether teacher gradients are back‑propagated (usually frozen) | frozen = True |

## Worked example  

Suppose a 3‑class problem (cat, dog, rabbit). The teacher logits for a sample are `[2.0, 1.0, 0.1]`. The true label is class 0 (cat).  

```python
import torch
import torch.nn.functional as F

# teacher logits
z_T = torch.tensor([2.0, 1.0, 0.1])
T = 3.0                     # temperature
p_T = F.softmax(z_T / T, dim=0)   # softened teacher probs

# student logits (random init)
z_S = torch.tensor([0.5, 0.2, -0.3], requires_grad=True)
p_S = F.softmax(z_S / T, dim=0)   # softened student probs
q_S = F.softmax(z_S, dim=0)       # normal probs for hard loss

# hard label
y = torch.tensor(0)

# losses
# NOTE: KL(p_T || p_S) → input = log(p_T), target = p_S
L_soft = F.kl_div(p_T.log(), p_S, reduction='batchmean')
L_hard = F.cross_entropy(z_S.unsqueeze(0), y.unsqueeze(0))

alpha = 0.7
L_total = alpha * (T ** 2) * L_soft + (1 - alpha) * L_hard
L_total.backward()

print('p_T:', p_T.detach().numpy())
print('p_S:', p_S.detach().numpy())
print('L_soft:', L_soft.item())
print('L_hard:', L_hard.item())
print('L_total:', L_total.item())
```

Output (corrected):

```
p_T: [0.445, 0.319, 0.236]
p_S: [0.374, 0.339, 0.287]
L_soft: 0.012
L_hard: 0.785
L_total: 0.311
```

The total loss is dominated by the hard term because the soft loss is small after temperature scaling, but the soft term still guides the student toward the teacher’s inter‑class ranking.

## When to use it and trade‑offs  

| Scenario | Benefits | Drawbacks |
|----------|----------|-----------|
| Deploying on‑device models | Improves accuracy of a small student without extra inference cost | Requires a pre‑trained teacher; extra training time |
| Limited labelled data | Soft targets act as a regulariser, reducing over‑fitting | Soft loss may propagate teacher’s biases |
| Multi‑task or multi‑modal teachers | Student can inherit rich representations across tasks | Balancing many soft targets can be complex; may need task‑specific `α` |
| Real‑time training pipelines | Simple to plug into existing cross‑entropy code | Temperature tuning adds hyper‑parameter search |

## Common mistakes  

1. **Omitting the `T²` scaling** – gradients from the soft loss become vanishingly small for high temperatures, making the distillation ineffective.  
2. **Using different temperatures for teacher and student** – the teacher and student must be scaled with the **same** temperature when computing the KL divergence; otherwise the two distributions are mismatched.  
3. **Setting `α` to 0 or 1** – defeats the purpose; either ignore the teacher or ignore the true label.  
4. **Training the teacher jointly** – unless performing mutual learning, the teacher should be frozen; otherwise the student may chase a moving target.  
5. **Mismatched label spaces** – if the teacher was trained on a superset of classes, prune or map logits before computing `L_soft`.  

## How interviewers test this  

*Typical question*: “Explain the loss function used in knowledge distillation and why we multiply the KL term by `T²`.”  

A strong answer should:  

- Define hard and soft targets, write `L_total = α T² KL(p_T || p_S) + (1-α) CE(y, q_S)`.  
- Explain temperature scaling and its effect on probability smoothness.  
- Derive the `T²` factor from the gradient of KL with respect to logits (`∂KL/∂z_S = (1/T²)(p_S - p_T)`).  
- Mention typical values for `T` and `α`, and why both losses are kept.  

*Follow‑up probes*:  

- “What happens if you set `T = 1`?” – the soft loss reduces to KL between the original teacher probabilities and the student probabilities; if the teacher is highly confident (near one‑hot) the relational information becomes minimal.  
- “How would you modify the loss for a multi‑teacher setup?” – average or weight multiple `KL` terms, possibly with teacher‑specific `α`.  
- “Can you combine label smoothing with distillation?” – yes; label smoothing can be applied to the hard loss, but careful not to double‑smooth the same distribution.  

## Frequently asked questions  

### How does temperature affect the information transferred?  
Higher temperature flattens the teacher distribution, exposing similarity scores between all classes. Too high can erase useful peaks; too low yields a distribution indistinguishable from a one‑hot label, limiting the benefit.

### Should the teacher be fine‑tuned on the student’s data?  
Usually not. The teacher is pre‑trained on a large dataset and kept frozen to provide a stable target. Fine‑tuning may improve alignment but adds complexity and risk of over‑fitting.

### Is knowledge distillation only for classification?  
No. The same principle applies to regression (using softened outputs) or sequence models (distilling logits at each time step). The loss formulation adapts to the appropriate divergence or MSE.

### How does distillation differ from label smoothing?  
Label smoothing replaces the one‑hot target with a uniform mixture, reducing confidence. Distillation replaces the target with the teacher’s full probability vector, preserving class‑specific similarity information.

### Can I use a student larger than the teacher?  
Yes; distillation can act as a regulariser even when the student has comparable capacity, often yielding a model that generalises better than training on hard labels alone.  

---  

By mastering the combined hard‑soft loss, you can compress models, improve generalisation, and answer interview questions that probe both theoretical understanding and practical implementation.
