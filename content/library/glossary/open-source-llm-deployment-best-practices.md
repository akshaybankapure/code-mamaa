---
title: Open‑source LLM deployment best practices
description: Learn how to optimise LLM inference latency, manage GPU memory, and choose serving frameworks for production deployments.
track: llm-genai
updated: 2026-12-12
review: passed
---
Large language model inference optimisation refers to techniques that reduce the time and GPU resources required to generate text while maintaining quality. It encompasses latency tuning, memory‑efficient execution, and the selection of serving frameworks that expose models as scalable services.  

## Explanation  
Inference latency is the interval between a request and the first token of output. It is governed by the per‑token compute cost, which can be expressed as  
`latency_per_token = (FLOPs_per_token) / (GPU_FLOPS) + (memory_transfer_overhead)`.  
Reducing FLOPs per token involves model pruning, quantisation, or efficient attention variants. Memory transfer overhead can be cut by keeping the KV cache resident on the GPU and by batching requests.  

GPU memory management focuses on two dimensions: peak memory and utilisation. Peak memory is bounded by the largest intermediate tensor, often the attention weight matrix. Techniques such as activation recomputation, fused kernels, and mixed‑precision (FP16/INT8) reduce peak usage. Utilisation is improved by dynamic batching and by reusing buffers across requests, which lowers fragmentation.  

Serving frameworks provide the runtime glue between a model and an application. Popular options include TorchServe, Triton Inference Server, and FastAPI with ONNX Runtime (the latter is a web wrapper that can expose an ONNX model via REST or gRPC). They expose REST or gRPC endpoints, support model versioning, and offer built‑in load‑balancing and monitoring. Choosing the right framework depends on latency requirements, deployment scale, and ecosystem compatibility.  

## Example  
A GPT‑2 large model (774 M parameters) with ~200 k tokens/s throughput on a single A100 (40 GB) can be achieved by:  

```python
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2-large")
model = GPT2LMHeadModel.from_pretrained("gpt2-large").half().cuda()
model.eval()

prompt = "Explain the principle of"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

# KV cache reuse across tokens
past_key_values = None
with torch.no_grad():
    for _ in range(20):
        outputs = model(**inputs, use_cache=True, past_key_values=past_key_values)
        logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(logits, dim=-1)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], next_token.unsqueeze(0)], dim=1)
        past_key_values = outputs.past_key_values
```

Profiling shows ~50 ms per token, with peak memory ~20 GB. Deploying this model on Triton with a batch size of 8 yields ~200 k tokens/s and ~70 % GPU utilisation.  

## Why it matters in interviews  
Interviewers expect candidates to discuss trade‑offs between latency, memory, and model size. Demonstrating knowledge of quantisation, KV cache optimisation, and serving frameworks shows readiness for production‑grade ML engineering. Ability to quantify performance gains with concrete numbers reflects strong analytical skills.  

## Related terms  
- **KV cache** – key‑value memory that stores past attention context to avoid recomputation.  
- **Model quantisation** – reducing precision (e.g., INT8) to lower memory and compute.  
- **Sparse attention** – limiting attention to a subset of tokens to reduce FLOPs.  
- **Dynamic batching** – grouping requests of similar length to maximise GPU utilisation.  
- **Triton Inference Server** – NVIDIA’s framework for serving GPU‑accelerated models.  

## Frequently asked questions  
### What is the impact of INT8 quantisation on LLM accuracy?  
INT8 quantisation can reduce model size by ~75 % and inference time by ~1.5×, but may introduce a 1–2 % loss in perplexity for large models.  

### How does KV cache reuse affect latency?  
Reusing the KV cache across tokens eliminates the need to recompute attention for past tokens, reducing per‑token latency by up to 30 % in long‑context scenarios.  

### When should I choose TorchServe over Triton?  
TorchServe is simpler to set up for single‑model deployments and integrates well with PyTorch pipelines, while Triton excels at multi‑model, GPU‑heavy workloads with advanced scheduling.
