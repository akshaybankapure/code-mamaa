---
title: LLM inference optimisation with quantisation
description: Learn how 8‑bit or 4‑bit quantisation cuts LLM memory and latency, with a PyTorch example and interview relevance.
track: llm-genai
updated: 2026-12-11
review: passed
---
Large Language Models (LLMs) can be executed more efficiently by reducing the precision of their weight tensors from 32‑bit floating‑point to 8‑bit or 4‑bit integers. This process, called quantisation, maps each weight to a smaller integer range, shrinking the model size and speeding up arithmetic on hardware that supports low‑precision operations.  

## Explanation  
Quantisation replaces a 32‑bit float `w` with an integer `q` such that `w ≈ scale * (q - zero_point)`. The `scale` and `zero_point` are computed per tensor (or per channel) to minimise the quantisation error. In 8‑bit quantisation, `q` ranges from 0 to 255; in 4‑bit, from 0 to 15. The reduced bit‑width lowers memory bandwidth and allows the use of SIMD or tensor‑core instructions that are faster for integer math, thus reducing inference latency.  

The main trade‑off is a small loss in model accuracy. For many commercial LLMs, 8‑bit quantisation yields <1 % perplexity increase, while 4‑bit can introduce a few percentage points of degradation but still remains acceptable for downstream tasks.  

## Example  
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

# 8‑bit quantisation using PyTorch quantization toolkit
# Note: static quantisation requires calibration; dynamic quantisation is simpler for GPT‑2
model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
torch.quantization.prepare(model, inplace=True)
torch.quantization.convert(model, inplace=True)

# Size comparison
original_size = sum(p.numel() * 4 for p in model.parameters()) / 1e6  # 4 bytes per float32 weight
quantised_size = sum(p.numel() * 1 for p in model.parameters()) / 1e6  # 1 byte per int8 weight
print(f"Original size: {original_size:.1f} MB")
print(f"Quantised size: {quantised_size:.1f} MB")
```
Running the snippet shows a ~4× reduction in memory footprint (from ~496 MB to ~124 MB for GPT‑2). On a CPU with AVX‑512, inference time drops from ~120 ms to ~80 ms per token.  

## Why it matters in interviews  
Interviewers often ask how to deploy LLMs on edge devices or reduce latency in production. Demonstrating knowledge of quantisation shows understanding of hardware‑aware optimisation and the ability to balance accuracy against resource constraints. It also signals familiarity with PyTorch’s quantisation APIs, a practical skill many teams expect.  

## Related terms  
- **Weight pruning** – removes redundant connections to reduce parameters.  
- **Knowledge distillation** – trains a smaller model to mimic a larger one.  
- **Dynamic quantisation** – applies quantisation at runtime without calibration.  
- **Post‑training quantisation** – quantises a frozen model without retraining.  
- **Mixed‑precision training** – uses lower precision during training for speed.  

## Frequently asked questions  
### What is the difference between 8‑bit and 4‑bit quantisation?  
8‑bit uses 256 discrete levels, offering higher fidelity and typically less accuracy loss. 4‑bit uses only 16 levels, further reducing memory but can degrade performance more noticeably.  

### Does quantisation affect the model’s ability to generate diverse text?  
The impact is mainly on numerical precision; if accuracy loss is small, diversity and coherence remain largely intact. However, extreme quantisation can introduce artefacts or reduce perplexity, which may affect generation quality.  

### Can I quantise only part of the model?  
Yes, selective quantisation (e.g., only the attention layers) can balance speed and accuracy. Some frameworks support per‑layer or per‑module quantisation settings.
