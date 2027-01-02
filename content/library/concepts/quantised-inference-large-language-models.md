---
title: Quantised Inference for Large Language Models
description: Learn integer quantisation (int8, int4) for LLM inference, covering intuition, algorithms, calibration, trade‑offs, pitfalls and interview tips.
track: ml-system-design
updated: 2026-12-17
review: flagged
---
Large language models (LLMs) are typically stored in 16‑ or 32‑bit floating point, which dominates memory and compute during inference. Integer quantisation reduces the weight and activation precision to 8‑ or 4‑bit integers, cutting memory bandwidth and enabling faster matrix‑multiply kernels, so serving LLMs at scale becomes cheaper and lower‑latency.  

## Intuition  

Floating‑point numbers give a wide dynamic range but most LLM parameters cluster around a narrow band of values after training. Quantisation exploits this redundancy by mapping a continuous range to a small set of discrete levels. The mapping is learned once (or calibrated on a small data slice) and then reused for every request, turning a dense FP32 GEMM into an integer GEMM that can run on SIMD, tensor‑core, or specialised ASICs.  

Think of a thermometer that reports temperature to the nearest degree instead of the nearest hundredth of a degree. The reading is less precise, but for most practical decisions the loss is negligible, while the thermometer can be built cheaper and respond faster.  

## How it works  

### 1. Choose a quantisation scheme  

| Scheme | Bit‑width | Symmetric? | Per‑tensor / Per‑channel | Typical use |
|--------|-----------|------------|--------------------------|-------------|
| int8   | 8         | yes        | per‑tensor or per‑channel | all layers, easy hardware support |
| int4   | 4         | often yes  | per‑channel (weights)    | large transformer blocks, aggressive compression |

*Symmetric* quantisation uses a single scale factor `s` and zero‑point `z = 0`. *Asymmetric* adds a non‑zero zero‑point to handle unsigned ranges, but incurs extra arithmetic.  

### 2. Compute scale (and zero‑point)  

For a tensor `X` with real values, define the quantised integer `Q` as  

```
Q = round( X / s ) + z
```

where `s = (max(X) - min(X)) / (q_max - q_min)` and `q_min`, `q_max` are the integer limits (e.g. -128, 127 for int8).  

When using per‑channel scaling, compute `s_c` for each output channel `c` of a weight matrix, keeping the same zero‑point (usually 0).  

### 3. Calibration  

Static calibration runs a small, representative dataset through the model in FP32, records activation min/max per layer, and stores the resulting scales. Two common strategies:  

* **Min‑max** – simple but sensitive to outliers.  
* **Percentile (e.g., 99.9 %)** – discards extreme values, yielding tighter scales and lower quantisation error.  

Calibration is performed once after fine‑tuning; the scales are baked into the model checkpoint.  

### 4. Quantised matrix multiplication  

During inference, the core operation is `Y = XW^T`. With quantised weights `W_q` and activations `X_q`, the integer GEMM computes  

```
Y_int = (X_q - z_x) @ (W_q - z_w).T
```

The result is an integer accumulator that may be 32‑bit to avoid overflow. After the GEMM, de‑quantise the output:  

```
Y = s_x * s_w * Y_int
```

If the next layer expects quantised activations, a re‑quantisation step applies its own scale `s_y` and zero‑point `z_y`.  

### 5. Optional fine‑tuning (QAT)  

Quantisation‑aware training (QAT) inserts fake‑quant nodes during back‑propagation, allowing the optimizer to adapt weights to the quantised representation. QAT typically recovers 0.5–1.0 % perplexity loss that naïve post‑training quantisation (PTQ) incurs, especially for int4.  

### 6. Runtime considerations  

* **Kernel selection** – CPUs use AVX‑512 VNNI for int8; GPUs use Tensor Cores with `torch.int8` or `torch.int4` (when supported).  
* **Memory layout** – per‑channel scales require storing an extra float per output channel; this overhead is negligible compared with the weight size reduction.  
* **Batch size** – integer kernels achieve higher utilisation at moderate batch sizes (e.g., 8–32 tokens per request).  

## Worked example  

Below is a minimal PTQ pipeline for a GPT‑style decoder using Hugging Face Transformers and `torch.quantization`. It quantises weights to int8 and calibrates activations on 100 random prompts.

```python
import torch
from transformers import GPT2Model, GPT2Tokenizer
from torch.quantization import quantize_dynamic, default_dynamic_qconfig

# Load model and tokenizer
model = GPT2Model.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()

# Prepare a small calibration set
calib_texts = [
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is transforming many industries.",
    # ... add ~100 sentences
]
calib_inputs = [
    tokenizer(t, return_tensors="pt")["input_ids"] for t in calib_texts
]

# Define a simple forward hook to capture activation ranges
activation_stats = {}

def capture_stats(module, inp, out):
    mins = out.min().item()
    maxs = out.max().item()
    activation_stats[module] = (mins, maxs)

# Register hooks on all Linear layers
for name, mod in model.named_modules():
    if isinstance(mod, torch.nn.Linear):
        mod.register_forward_hook(capture_stats)

# Run calibration
with torch.no_grad():
    for ids in calib_inputs:
        model(ids)

# Build per‑tensor scales from captured stats (percentile could be added)
scales = {mod: (mx - mn) / 255.0 for mod, (mn, mx) in activation_stats.items()}

# Apply dynamic int8 quantisation (weights only)
qconfig = default_dynamic_qconfig
qmodel = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

# Verify speedup (simple timing)
import time
ids = tokenizer("Quantisation reduces latency.", return_tensors="pt")["input_ids"]
t0 = time.time()
with torch.no_grad():
    _ = qmodel(ids)
print("Latency (ms):", (time.time() - t0) * 1000)
```

The script reduces the model size from ~500 MB (FP32) to ~125 MB (int8) and typically cuts single‑prompt latency by 30‑40 % on a modern CPU.  

## When to use it and trade‑offs  

| Scenario | Recommended bit‑width | Accuracy impact | Latency / cost benefit | Remarks |
|----------|----------------------|-----------------|------------------------|---------|
| Cloud API serving many short queries | int8 (per‑tensor) | < 0.5 % perplexity rise | 30 % faster, 4× memory reduction | Simple to deploy, hardware‑agnostic |
| On‑device LLM (e.g., mobile) | int4 (per‑channel) | 1–2 % perplexity rise | 2‑3× speedup, 8× memory reduction | May need QAT to stay usable |
| Real‑time chat with strict SLA | int8 + QAT | negligible | Highest throughput, low tail latency | Requires extra training step |
| Research prototyping, no latency constraints | FP16 or FP32 | baseline | None | Keep full precision for debugging |

The primary trade‑off is **accuracy vs. resource savings**. Aggressive int4 quantisation can degrade generation quality, especially for rare token probabilities. Calibration quality and the presence of outliers dominate the error; percentile clipping often mitigates this.  

## Common mistakes  

1. **Using min‑max on outlier‑rich activations** – leads to overly large scales, wasting integer resolution. Prefer percentile or KL‑divergence based clipping.  
2. **Quantising only weights but leaving activations in FP32** – saves memory but does not achieve the full latency benefit; mixed‑precision kernels may still fall back to FP32 paths.  
3. **Neglecting per‑channel scaling for large linear layers** – a single scale can cause > 5 % perplexity loss on transformer feed‑forward networks.  
4. **Skipping calibration after fine‑tuning** – fine‑tuned models often shift activation distributions; re‑calibrate to avoid drift.  
5. **Assuming int4 is universally supported** – many CPUs lack int4 kernels; fallback to emulation negates speed gains. Verify hardware support before committing.  

## How interviewers test this  

* **Conceptual question** – “Explain why integer quantisation is useful for LLM inference.” A strong answer mentions memory bandwidth, cache utilisation, and hardware integer kernels, and contrasts with FP16/FP32.  
* **Algorithmic walk‑through** – “Describe the steps to quantise a transformer layer post‑training.” Expect mention of scale/zero‑point computation, calibration strategy, per‑channel vs per‑tensor, and the integer GEMM formula.  
* **Design scenario** – “You must deploy a 30 B parameter model on a GPU‑cluster with a 10 ms latency SLA. What compression techniques would you combine?” Look for quantisation (int8 or int4), possible activation‑sparsity, and model‑parallelism references (e.g., [Model Parallelism Strategies for Large Transformers](/library/cheat-sheets/model-parallelism-strategies-large-transformers/)).  
* **Follow‑up** – “How would you verify that quantisation has not broken the model’s calibration?” Expect discussion of perplexity on a held‑out set, calibration metrics, and possibly a brief mention of [Calibration of probabilistic language models](/library/glossary/calibration-language-models/).  

Interviewers may also ask you to write pseudo‑code for a calibration loop or to discuss the impact of quantisation on beam search stability.  

## Frequently asked questions  

### How does int4 quantisation differ from int8 in practice?  
Int4 halves the bit‑width, giving roughly 8× memory reduction, but the integer range is only -8 to 7 (signed) or 0‑15 (unsigned). This forces tighter clipping and usually requires per‑channel scales and QAT to keep generation quality acceptable.  

### Can I quantise only the feed‑forward layers and keep attention matrices in FP16?  
Yes. Hybrid schemes keep attention in higher precision to preserve softmax stability while compressing the larger feed‑forward weights. This yields a middle ground in latency and accuracy.  

### What hardware supports int4 inference today?  
Recent NVIDIA Hopper GPUs expose Tensor Core instructions for int4, and some ASICs (e.g., Google TPU v5e) provide int4 matmul. CPUs generally lack native int4, so they emulate it with int8, incurring a modest slowdown.  

### Does quantisation affect the model’s ability to handle long contexts?  
Indirectly. Reduced precision can increase rounding error accumulation over many transformer blocks, which may be more noticeable for very long sequences. Using per‑layer scaling and occasional FP16 residual connections mitigates the effect.  

### How often should I re‑calibrate after fine‑tuning on new data?  
Whenever the fine‑tuning dataset shifts the activation distribution significantly—typically after each major training epoch or when validation perplexity changes by > 1 %. Re‑calibration is cheap compared with a full QAT run.  

---  

*Relevant internal links*: [Model Parallelism Strategies for Large Transformers](/library/cheat-sheets/model-parallelism-strategies-large-transformers/), [Calibration of probabilistic language models](/library/glossary/calibration-language-models/), [Model Deployment Pipelines for ML Systems](/library/interview-questions/model-deployment-pipelines-for-ml-systems/), [Inference Latency Optimisation Techniques](/library/cheat-sheets/inference-latency-optimisation-techniques/).
