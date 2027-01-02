---
title: Prompt‑tuning versus full fine‑tuning trade‑offs
description: Learn the trade‑offs between prompt‑tuning, LoRA adapters and full fine‑tuning, covering memory use, training speed, and generalisation impact.
track: ml-coding
updated: 2026-12-23
review: flagged
---
Prompt‑tuning, LoRA, and full‑model fine‑tuning are three ways to adapt a large language model (LLM) to a downstream task. They differ in how many parameters are updated, the hardware footprint during training, and the degree of task‑specific knowledge that can be captured, making the choice critical for production‑scale deployments.  

## Intuition  

Full fine‑tuning rewrites the entire weight matrix of the model. It gives the model complete freedom to reshape its internal representations, which often yields the highest accuracy but requires storing a full copy of the model for each task and many GPU‑hours of training.  

Prompt‑tuning treats the model as a frozen black box and learns a short sequence of virtual tokens that are prepended to every input. Those tokens steer the attention patterns without touching any original weights, so the parameter budget is tiny (often < 0.1 % of the model).  

LoRA (Low‑Rank Adaptation) sits between the two extremes. It freezes the original weights and injects trainable low‑rank matrices into each linear layer: `W_new = W + A·Bᵀ` where `A ∈ ℝ^{d×r}` and `B ∈ ℝ^{d×r}` with rank `r << d`. The original model remains unchanged, yet the added matrices can capture task‑specific transformations with a modest parameter count (typically 1‑5 % of the base model).  

All three methods exploit the fact that LLMs already contain rich, generic knowledge. Prompt‑tuning leans on that knowledge alone, LoRA adds a lightweight “adapter” that reshapes it, and full fine‑tuning rewrites it.  

## How it works  

### Full fine‑tuning  
1. Load the pre‑trained model `θ`.  
2. Define a loss `ℓ(ŷ, y)` for the downstream task (e.g., cross‑entropy).  
3. Compute gradients `g = ∇_θ ℓ`.  
4. Update **every** parameter: `θ ← θ – η·g` (optionally with weight decay, momentum, etc.).  

No special formulas beyond standard stochastic gradient descent. The entire parameter set `|θ|` is stored in GPU memory for forward and backward passes.  

### Prompt‑tuning  
1. Initialise a prompt embedding matrix `P ∈ ℝ^{L×d}` where `L` is the prompt length and `d` the model hidden size.  
2. For each input `x`, construct `x' = concat(P, x)`.  
3. Forward‑propagate `x'` through the frozen model `θ`.  
4. Compute loss `ℓ` on the model output.  
5. Back‑propagate only into `P`: `P ← P – η·∇_P ℓ`.  

Key formula: `ŷ = f_θ(concat(P, x))`. The model’s parameters `θ` are never updated, so memory use is dominated by the original model plus the tiny prompt matrix.  

### LoRA  
For each linear layer with weight `W ∈ ℝ^{d_out×d_in}`:  

1. Freeze `W`.  
2. Initialise low‑rank matrices `A ∈ ℝ^{d_out×r}` and `B ∈ ℝ^{d_in×r}` (often with `r = 4` or `8`).  
3. Replace the forward computation with  
   `z = (W + α·A·Bᵀ)·x` where `α` is a scaling factor (commonly `α = 1`).  
4. During back‑propagation, compute gradients only for `A` and `B`.  

The effective parameter count per layer is `2·d·r` instead of `d·d`. Across a 7 B‑parameter transformer, a LoRA rank of `8` adds roughly 30 M trainable parameters, far less than full fine‑tuning but enough to modify hidden‑state dynamics.  

## Worked example  

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "facebook/opt-1.3b"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
model.requires_grad_(False)          # freeze for prompt‑tuning / LoRA

# ----- Prompt‑tuning -----
prompt_len = 10
hidden_dim = model.config.hidden_size
prompt_emb = torch.nn.Parameter(torch.randn(prompt_len, hidden_dim, dtype=torch.float16))

def forward_prompt(input_ids):
    # embed tokens, prepend prompt, run through model
    inputs = model.transformer.wte(input_ids)          # shape (B, N, D)
    prompt = prompt_emb.unsqueeze(0).expand(inputs.size(0), -1, -1)
    x = torch.cat([prompt, inputs], dim=1)
    return model.lm_head(model.transformer(x))[..., :-prompt_len, :]

# ----- LoRA (rank 4) -----
rank = 4
lora_A = torch.nn.Parameter(torch.randn(model.config.hidden_size, rank, dtype=torch.float16))
lora_B = torch.nn.Parameter(torch.randn(rank, model.config.hidden_size, dtype=torch.float16))

def lora_forward(input_ids):
    # original forward
    out = model(input_ids).logits
    # add low‑rank update to the final projection
    delta = (lora_A @ lora_B) * 0.5          # α = 0.5 scaling
    out = out + delta
    return out

# tiny training loop (single batch)
optimizer = torch.optim.Adam([prompt_emb], lr=1e-3)   # prompt‑tuning
# optimizer = torch.optim.Adam([lora_A, lora_B], lr=1e-3)  # LoRA

input_ids = tokenizer("Translate English to French: Hello world.", return_tensors="pt").input_ids
labels = tokenizer("Bonjour le monde.", return_tensors="pt").input_ids

logits = forward_prompt(input_ids)   # or lora_forward(input_ids)
loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
loss.backward()
optimizer.step()
print(f"loss: {loss.item():.4f}")
```

*Numbers*:  
- Full fine‑tuning of OPT‑1.3B requires ≈ 5 GB GPU memory for activations plus 5 GB for gradients.  
- Prompt‑tuning adds only `10 × 2048 ≈ 20 k` parameters (≈ 0.001 % of the model). Memory overhead is negligible.  
- LoRA with rank 4 adds `2 × 2048 × 4 ≈ 16 k` parameters per linear layer; across ~30 M linear layers the total is ≈ 30 M parameters (≈ 2 % of the base model).  

Training speed (tokens/second) on a single A100:  
- Full fine‑tuning: ~ 12 k tokens/s (gradient sync dominates).  
- Prompt‑tuning: ~ 22 k tokens/s (no backward through large weight matrices).  
- LoRA: ~ 18 k tokens/s (extra mat‑mul for low‑rank update).  

## When to use it and trade‑offs  

| Method            | Parameter budget | GPU memory (training) | Speed (tokens/s) | Typical accuracy impact | Best for |
|-------------------|------------------|-----------------------|------------------|------------------------|----------|
| Full fine‑tuning  | 100 % of model   | + gradients ≈ 2× base | slow (≈ 12k)     | Highest possible (task‑specific) | Large dataset, unlimited compute |
| Prompt‑tuning     | < 0.1 %          | same as inference only | fast (≈ 22k)     | Good for tasks aligned with pre‑training | Few‑shot, rapid prototyping, multi‑task serving |
| LoRA              | 1‑5 %            | modest extra (low‑rank) | moderate (≈ 18k) | Near full fine‑tuning for many tasks | Mid‑size data, need parameter efficiency |

*Key observations*  
- Memory scales with the number of trainable parameters only for the backward pass. Prompt‑tuning keeps the backward graph tiny.  
- Generalisation often follows the bias‑variance trade‑off: full fine‑tuning reduces bias but can increase variance on small datasets; prompt‑tuning has high bias but low variance. See [/library/concepts/bias-variance-tradeoff/] for details.  
- LoRA’s low‑rank assumption works best when task‑specific changes are linear in the hidden space; it may struggle with tasks requiring deep restructuring (e.g., changing the model’s tokenisation).  

## Common mistakes  

1. **Forgetting to freeze the base model** – updating both `θ` and LoRA matrices defeats the purpose and blows up memory.  
2. **Choosing a prompt length that is too short** – the model may not have enough “steering” capacity; empirical studies suggest 10‑20 tokens for 1‑2 B‑parameter models.  
3. **Neglecting scaling factor `α` in LoRA** – without proper scaling the low‑rank update can be dwarfed by the frozen weights, leading to no learning.  
4. **Using the same learning rate for prompt/LoRA as for full fine‑tuning** – the small parameter set often benefits from a higher LR (e.g., 1e‑3 vs 1e‑5).  
5. **Evaluating only on training loss** – because prompt‑tuning can overfit the prompt tokens, validation on a held‑out set is essential; early‑stopping strategies from [/library/concepts/early-stopping-with-validation-curves/] apply.  

## How interviewers test this  

*Typical question*: “Explain the differences between prompt‑tuning, LoRA, and full fine‑tuning. When would you pick each?”  

A strong answer should:  
- Define each method concisely.  
- Mention parameter count, memory impact, and training speed.  
- Discuss accuracy vs. data size trade‑offs, referencing bias‑variance if appropriate.  
- Cite a concrete scenario (e.g., serving 100 downstream tasks on a single GPU → prompt‑tuning; medium‑size domain adaptation → LoRA).  

*Follow‑up probes*:  
- “How does LoRA affect the KV cache during inference?” – Expect discussion of unchanged cache because the base weights are unchanged; only the final projection is altered.  
- “What learning‑rate schedule would you use for LoRA?” – Mention that a simple cosine decay or linear warm‑up works; refer to [/library/concepts/learning-rate-schedules-deep-networks/].  
- “Can you combine prompt‑tuning with LoRA?” – Yes, they are orthogonal; you can prepend a learned prompt and also add adapters to layers.  

Interviewers may also present a code snippet with a bug (e.g., forgetting `requires_grad_(False)`) and ask the candidate to identify the memory issue.  

## Frequently asked questions  

### How many prompt tokens are usually enough?  
Empirically 10‑20 tokens suffice for models up to a few billion parameters; larger models may need 30‑50 tokens, but the marginal gain diminishes beyond that.  

### Does LoRA work for vision Transformers as well as language models?  
Yes, the low‑rank adaptation principle is model‑agnostic. In vision Transformers the same `W + A·Bᵀ` replacement is applied to the projection matrices of each attention block.  

### Can I fine‑tune only the final layer and call it LoRA?  
No. LoRA specifically adds low‑rank updates to *all* linear layers (or a selected subset) while keeping the original weights frozen. Updating a single layer without low‑rank factorisation is just standard adapter training.  

### What is the impact on inference latency?  
Prompt‑tuning adds no latency; LoRA adds a small matrix multiplication per layer, typically < 1 ms on a GPU for a 1 B‑parameter model, which is often acceptable in production.  

### How does parameter efficiency affect model calibration?  
Smaller adaptations (prompt or LoRA) tend to preserve the original model’s confidence distribution, so calibration may remain similar to the base model. Full fine‑tuning can shift probabilities, requiring post‑hoc calibration methods such as temperature scaling (see [/library/interview-questions/model-calibration-techniques/]).  

---  

Understanding these trade‑offs enables you to select the right adaptation technique for the constraints of your project, whether that is minimizing GPU cost, maximising throughput, or squeezing the last few percentage points of accuracy.
