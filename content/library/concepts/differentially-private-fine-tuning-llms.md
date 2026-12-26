---
title: Differentially Private Fine‑Tuning of LLMs
description: Learn how DP‑SGD fine‑tunes large language models with clipping, noise schedules, and privacy budgets, and how interviewers probe your understanding.
track: ml-system-design
updated: 2026-12-17
review: passed
---
Large language models (LLMs) can be adapted to sensitive domains by training on private data, but naïve fine‑tuning leaks individual records. Differentially private stochastic gradient descent (DP‑SGD) adds calibrated noise to gradients, providing a provable privacy guarantee while preserving most of the model’s utility.

## Intuition  

DP‑SGD treats each training example as a bounded contribution to the model update. Before aggregation, every per‑example gradient is clipped to a fixed ℓ₂ norm C, limiting the influence of any single record. Random Gaussian noise with scale σ·C is then added to the **sum** of the clipped gradients (or equivalently to the average with variance scaled by 1/B). The noise masks the exact contribution of any individual, and the cumulative privacy loss is tracked with a privacy accountant (e.g., moments accountant). The result is an (ε, δ)‑differential privacy guarantee: an adversary observing the fine‑tuned model cannot tell whether any specific record was present, beyond the small parameters ε and δ.

Why it matters: many regulated sectors—healthcare, finance, legal—must protect user data while still benefiting from LLM capabilities such as summarisation or question answering. DP‑SGD enables a single fine‑tuned model to serve those use cases without exposing raw training data.

## How it works  

1. **Pre‑processing**  
   * Tokenise the private corpus and batch it (batch size B).  
   * Optionally apply *gradient‑accumulation* to simulate larger B when GPU memory is limited.

2. **Per‑example gradient computation**  
   For each example *i* in the batch, compute the gradient of the loss L with respect to model parameters θ:  
   `g_i = ∇_θ L(θ; x_i, y_i)`.

3. **Clipping**  
   Clip each gradient to norm C:  
   `g_i^c = g_i * min(1, C / ||g_i||_2)`.  
   This guarantees `||g_i^c||_2 ≤ C`.

4. **Aggregation**  
   Sum the clipped gradients:  
   `g_sum = Σ_i g_i^c`.

5. **Noise addition**  
   Sample noise `z ~ N(0, σ^2 C^2 I)` and add it to the sum, then average:  
   `ĝ = (1/B) * (g_sum + z)`.  
   σ is the *noise multiplier*; larger σ yields **stronger** privacy (lower ε) but degrades utility.

6. **Parameter update**  
   Apply a standard optimiser (e.g., Adam) using the noisy gradient `ĝ`.  

7. **Privacy accounting**  
   After each iteration, update the accountant with the sampling probability `q = B / N` (N = total private examples) and σ. The moments accountant or Rényi DP accountant returns the current (ε, δ) after T steps.

8. **Noise schedule (optional)**  
   Instead of a constant σ, schedule it over epochs: start with a higher σ to protect early updates, then decay to a lower σ for fine‑grained tuning. The accountant must be fed the exact σ per step.

9. **Early stopping & validation**  
   Use a public validation set (non‑private) to monitor performance. Early stopping prevents unnecessary privacy loss from extra epochs.

### Key formulas (plain text)

*Clipping factor*: `α_i = min(1, C / ||g_i||_2)`  
*Clipped gradient*: `g_i^c = α_i * g_i`  
*Noisy aggregated gradient*: `ĝ = (1/B) Σ_i g_i^c + N(0, σ^2 C^2 / B I)`  
*Privacy loss*: accountant computes ε given q, σ, T, and δ (typically δ = 1 / |D|).

## Worked example  

Suppose we fine‑tune a 1.3 B‑parameter LLM on a private medical Q&A dataset of 50 000 examples. We choose:

* Batch size B = 256 → sampling probability q = 256 / 50 000 ≈ 0.0051  
* Clipping norm C = 1.0  
* Noise multiplier σ = 1.2 (Gaussian noise std = 1.2·C)  
* Number of epochs = 3 → total steps T = (50 000 / 256) * 3 ≈ 586  

The following Python snippet uses the Opacus library (PyTorch) to implement DP‑SGD:

```python
import torch
from torch import nn, optim
from opacus import PrivacyEngine
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "facebook/opt-1.3b"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

optimizer = optim.AdamW(model.parameters(), lr=5e-5)
privacy_engine = PrivacyEngine(
    model,
    sample_rate=256 / 50000,
    alphas=[10, 100],
    noise_multiplier=1.2,
    max_grad_norm=1.0,
)

privacy_engine.attach(optimizer)

for epoch in range(3):
    for batch in private_dataloader:          # yields dict with 'input_ids', 'labels'
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
    epsilon, best_alpha = privacy_engine.get_privacy_spent(delta=1e-5)
    print(f"Epoch {epoch+1}: ε = {epsilon:.2f}")

# After training, ε ≈ 3.1 for δ=1e-5
```

Running this loop reports ε ≈ 3.1, a level often regarded as acceptable for medical data under many regulations. The validation loss on a public benchmark shows only a 2 % degradation compared with non‑private fine‑tuning, illustrating the typical utility‑privacy trade‑off.

## When to use it and trade‑offs  

| Scenario | Recommended use | Privacy budget (ε) | Expected utility impact |
|----------|----------------|--------------------|--------------------------|
| Highly regulated data (PHI, PII) | DP‑SGD fine‑tuning | ≤ 3 (δ ≈ 1/|D|) | Slight drop (1‑3 %) if noise schedule is tuned |
| Large public‑plus‑private mix | DP‑SGD on private subset only | 3‑5 | Moderate drop; can compensate with more epochs |
| Low‑risk internal data | Standard fine‑tuning may suffice | N/A | Highest possible performance |
| Real‑time adaptation (online learning) | DP‑SGD with micro‑batches | ≤ 1 per update, cumulative ε tracked | Higher noise per step; may need larger model capacity |

Key trade‑offs:

* **Noise vs accuracy** – Higher σ (lower ε) protects privacy but adds variance to updates, hurting convergence.  
* **Clipping norm C** – Small C reduces per‑example influence but may over‑clip informative gradients, slowing learning.  
* **Batch size** – Larger B reduces sampling probability q, improving ε for a fixed number of steps, but increases memory demand.  
* **Number of epochs** – More passes increase ε roughly linearly, so early stopping is crucial.

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting to set `max_grad_norm` in the optimiser | Gradients are unbounded, breaking the DP guarantee | Always attach a clipping mechanism (Opacus, TF‑Privacy, etc.) |
| Using a public validation set that contains private records | Leaks information through model selection | Split data strictly; keep validation public or use a held‑out public benchmark |
| Reporting only ε without δ | δ determines the probability of a privacy breach; omitting it misleads stakeholders | Always quote (ε, δ) together |
| Applying DP only to the final linear head | Earlier layers still receive raw gradients, exposing data | Apply DP‑SGD to all trainable parameters, or use a hybrid approach with frozen lower layers and DP only on adapters |
| Ignoring the effect of gradient accumulation on q | Accumulation changes the effective batch size, altering privacy accounting | Re‑compute q = (effective batch size) / N and feed it to the accountant |

## How interviewers test this  

* **Conceptual question**: “Explain why clipping is necessary in DP‑SGD.”  
  *Strong answer*: Discuss per‑example influence, ℓ₂ bound, and how clipping enables a known sensitivity for the Gaussian mechanism. Mention that without clipping the noise scale would have to cover worst‑case gradients, making training infeasible.  

* **Algorithmic walk‑through**: “Write the DP‑SGD update rule and describe each term.”  
  *Strong answer*: Provide the three‑step formula (clip, aggregate, add noise) and explain C, σ, q, and the privacy accountant.  

* **Design scenario**: “You need to fine‑tune a 7 B‑parameter LLM on 100 k private support tickets. What hyper‑parameters would you choose and why?”  
  *Strong answer*: Reason about batch size limited by GPU memory, choose C≈1.0, start with σ≈1.0, compute q, estimate ε using moments accountant, suggest a noise schedule, and propose early stopping on a public validation set.  

* **Follow‑up**: “How does the privacy budget affect downstream performance, and how would you mitigate a high ε?”  
  *Strong answer*: Cite the utility‑privacy trade‑off, suggest increasing batch size, using parameter‑efficient adapters, or employing a hybrid approach (public pre‑training + DP fine‑tuning).  

* **Systems‑level**: “What changes are needed in the data pipeline to support DP‑SGD at scale?”  
  *Strong answer*: Mention per‑example gradient computation, sharding for distributed clipping, secure random number generation for noise, and integration with a privacy accountant that aggregates across workers.

## Frequently asked questions  

### How is the privacy budget (ε) actually computed?  
The accountant tracks the composition of Gaussian mechanisms across training steps. Using the moments accountant, it sums the log‑moments of the privacy loss random variable for each step, then converts the total to (ε, δ) via a tail‑bound. Libraries like Opacus or TensorFlow Privacy implement this automatically.

### Does DP‑SGD work with parameter‑efficient tuning methods such as LoRA?  
Yes. You can freeze the base model and apply DP‑SGD only to the low‑rank adapters. This reduces the number of parameters, allowing a smaller noise multiplier for the same ε, often improving utility while still protecting the private data that influences the adapters.

### Can I combine DP‑SGD with federated learning?  
Both aim at privacy, but they address different threat models. Federated learning limits raw data movement; DP‑SGD adds a formal guarantee on the aggregated model. Using DP‑SGD on the server‑side aggregation step yields the guarantees described in the [federated learning privacy guarantees](/library/glossary/federated-learning-privacy/) glossary entry.

### What impact does the choice of optimizer have on DP‑SGD?  
Adaptive optimizers (Adam, AdamW) are compatible, but the noise is added to the *raw* gradient before the optimizer’s moment updates. Some practitioners observe slightly higher variance with Adam; switching to SGD with momentum can simplify analysis but may require more epochs.

### Is it safe to release the fine‑tuned model publicly if ε = 5?  
ε = 5 is considered a moderate privacy level; whether it is acceptable depends on the data sensitivity, regulatory requirements, and the chosen δ. For highly sensitive domains, ε ≤ 3 is often recommended. Always perform a risk assessment and consider additional safeguards such as model watermarking or usage monitoring.
