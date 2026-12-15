---
title: Model quantisation for LLMs
description: Learn how post‑training and quantisation‑aware training compress LLMs to 8‑bit or 4‑bit, the maths behind it, trade‑offs and interview tips.
track: llm-genai
updated: 2026-12-15
review: passed
---
What model quantisation does is reduce the numeric precision of a language model’s weights and activations, typically from 16‑ or 32‑bit floating point to 8‑ or 4‑bit integers. It matters because it cuts memory, bandwidth and latency, enabling inference on cheaper hardware while keeping most of the original quality.  

## Intuition  

Think of a model’s parameters as a long list of real numbers that encode knowledge. Most of these numbers are not uniformly important; many lie in a narrow range and can be represented coarsely without noticeably changing the model’s behaviour. Quantisation groups nearby values into a small set of discrete levels (e.g., 256 levels for 8‑bit). During inference the model performs the same linear algebra but with integer arithmetic, which modern CPUs/GPUs execute faster and with less power.  

Post‑training quantisation (PTQ) treats a fully trained model as a black box: it collects statistics on activation ranges, chooses scaling factors, and rounds weights to integers. Quantisation‑aware training (QAT) simulates the rounding error during training, allowing the optimiser to adapt the parameters to the lower‑precision representation. QAT usually recovers more accuracy, especially for aggressive 4‑bit schemes.  

## How it works  

1. **Choose a quantisation scheme**  
   *Uniform affine*: each tensor `T` is represented by an integer tensor `T_int` and two scalars `scale`, `zero_point`.  
   `T ≈ scale * (T_int - zero_point)`.  

2. **Collect calibration data** (PTQ only)  
   Run a few forward passes on a representative dataset, record per‑layer min/max of activations.  
   `scale = (max - min) / (2^b - 1)` where `b` is the target bit‑width (8 or 4).  
   `zero_point = round(-min / scale)`.  

3. **Weight quantisation**  
   For each weight matrix `W`:  
   `W_int = round(W / scale_w) + zero_point_w`.  
   Store `W_int` as `uint8` or `int4` (packed into bytes).  

4. **Activation quantisation** (runtime)  
   After each linear layer, the floating‑point output `a` is quantised:  
   `a_int = round(a / scale_a) + zero_point_a`.  
   Subsequent matrix multiply uses integer arithmetic, then de‑quantises the result for the next layer.  

5. **Quantisation‑aware training**  
   *Fake quantisation*: during the forward pass, insert the quantisation/de‑quantisation steps but keep gradients flowing through the straight‑through estimator (STE).  
   STE approximates `d round(x)/dx ≈ 1` for values inside the clipping range, allowing back‑propagation despite the non‑differentiable rounding.  

6. **Loss scaling (optional)**  
   For 4‑bit, the dynamic range is tiny; a per‑channel or per‑group scaling (e.g., 32‑channel groups) expands the effective range and reduces overflow.  

7. **Fine‑tuning** (QAT)  
   Continue training for a few epochs (often < 5 % of the original steps) with a small learning rate (e.g., 1e‑4) to let the model compensate for quantisation error.  

Key formulas (plain text):  

* `scale = (max - min) / (2^b - 1)`  
* `zero_point = round(-min / scale)`  
* `int_val = round(real_val / scale) + zero_point`  
* `real_val ≈ scale * (int_val - zero_point)`  

## Worked example  

```python
import torch
import torch.nn as nn

# Simple linear layer as a stand‑in for a transformer feed‑forward block
linear = nn.Linear(768, 3072, bias=False)
torch.manual_seed(0)
linear.weight.data.normal_(mean=0.0, std=0.02)

# Fake quantisation function (8‑bit uniform affine)
def quantize_tensor(x, bits=8):
    qmin = 0
    qmax = 2**bits - 1
    min_val, max_val = x.min(), x.max()
    scale = (max_val - min_val) / (qmax - qmin + 1e-8)
    zero_point = qmin - torch.round(min_val / scale).int()
    x_int = torch.clamp(torch.round(x / scale) + zero_point, qmin, qmax).int()
    return x_int, scale, zero_point

# Quantise weights
W_int, scale_w, zp_w = quantize_tensor(linear.weight.data, bits=8)

# De‑quantise for a forward pass (simulating integer matmul)
def dequantize(x_int, scale, zp):
    return scale * (x_int.float() - zp)

W_deq = dequantize(W_int, scale_w, zp_w)

# Verify error
rel_error = (linear.weight.data - W_deq).abs().mean() / linear.weight.data.abs().mean()
print(f"Mean relative error after 8‑bit PTQ: {rel_error:.4%}")
```

Typical output (seed‑dependent) shows a mean relative error around **0.5 %**, which is small enough that, for many LLMs, the impact on downstream metrics such as perplexity is negligible (often well under a 1 % relative change). Switching `bits=4` raises the error to roughly **1–2 %**, and QAT is usually required to close the gap.  

## When to use it and trade‑offs  

| Scenario                              | Preferred method | Bit‑width | Memory reduction* | Latency gain | Accuracy impact |
|--------------------------------------|------------------|-----------|-------------------|--------------|-----------------|
| Edge device with < 2 GB RAM          | PTQ (fast)       | 8‑bit     | ~2× (fp16→int8)   | 1.5–2×       | < 0.5 % loss |
| Server‑side inference, cost‑sensitive| QAT (few epochs) | 4‑bit     | ~4× (fp16→int4)   | 2–3×         | < 1 % loss after fine‑tune |
| Research prototyping, no time budget | PTQ only         | 8‑bit     | ~2×               | modest       | acceptable for large models |
| Safety‑critical deployment           | QAT + per‑channel scaling | 4‑bit | ~4× | high | must validate on held‑out set |

\*Memory reduction is relative to the common fp16 representation used for LLM inference.  

Key considerations: calibration data must reflect the target workload; per‑channel scaling mitigates outliers; integer arithmetic support varies across hardware (e.g., Nvidia Tensor Cores favour 8‑bit, Hopper GPUs expose dedicated 4‑bit Tensor Core instructions, while older GPUs only support 8‑bit).  

## Common mistakes  

* **Using a single global scale** – ignores per‑layer dynamic range, causing saturation in early layers. Prefer per‑tensor or per‑channel scales.  
* **Insufficient calibration data** – PTQ calibrated on a tiny batch yields poor activation statistics, leading to large accuracy drops.  
* **Quantising biases** – biases are usually kept in higher precision; quantising them adds unnecessary error.  
* **Neglecting overflow** – 4‑bit integer accumulation can overflow; use a wider accumulator (e.g., int32) or enable fused‑multiply‑add with proper scaling.  
* **Skipping fine‑tuning after 4‑bit PTQ** – without QAT the model often loses > 5 % accuracy on language tasks.  

## How interviewers test this  

* **Typical question**: “Explain the difference between post‑training quantisation and quantisation‑aware training for LLMs.”  
  *Strong answer*: define both, mention calibration vs fake quantisation, discuss why QAT recovers accuracy, and note hardware implications.  
* **Follow‑up**: “What are the main challenges when moving from 8‑bit to 4‑bit?” – expect discussion of reduced dynamic range, need for per‑channel scaling, and why QAT becomes essential.  
* **Design problem**: “You have a 13 B parameter model that must run on a 12 GB GPU. Outline a quantisation plan.” – look for calibration data selection, choice of 4‑bit QAT, packing strategy, and validation metrics (e.g., perplexity).  
* **Coding prompt**: “Implement a simple uniform affine quantiser in PyTorch.” – they assess understanding of scale, zero‑point, clipping, and STE.  

Interviewers may also ask you to compare quantisation with other inference optimisations such as KV cache or sparse attention; linking to [KV cache in LLM inference explained](/library/concepts/kv-cache/) shows broader knowledge.  

## Frequently asked questions  

### How much does quantisation affect perplexity?  
Perplexity typically rises by a small amount (often well under 1 % relative change) for 8‑bit PTQ on well‑calibrated models; 4‑bit QAT can keep the increase similarly modest after a few fine‑tuning epochs, though the exact impact varies by model and dataset.  

### Can I quantise only the encoder of an encoder‑decoder model?  
Yes, but the decoder often dominates latency. Quantising both parts yields the biggest gain; otherwise you must ensure the decoder’s activation ranges are still compatible with the chosen scale.  

### Do I need to quantise the KV cache?  
Quantising KV‑cache entries (usually fp16) to int8 can further cut memory, but most hardware already stores them in fp16. The benefit is modest and may require custom kernels.  

### What hardware supports 4‑bit integer matrix multiply?  
Recent Nvidia GPUs (Hopper (H100) and newer) expose dedicated 4‑bit integer Tensor Core instructions; Ada Lovelace GPUs provide 4‑bit support through specialized kernels or emulation. CPUs currently offer only 8‑bit VNNI instructions. Verify kernel availability before committing to 4‑bit.  

### Is quantisation compatible with LoRA or other PEFT methods?  
Yes. LoRA adapters are small rank‑updates; they can be kept in higher precision while the base model is quantised, preserving the fine‑tuned behaviour. This hybrid approach is common in production.
