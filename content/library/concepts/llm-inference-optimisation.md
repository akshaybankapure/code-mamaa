---
title: LLM inference optimisation
description: Learn how tensor parallelism, quantisation, and sparsity reduce LLM inference latency, their mechanics, trade‑offs, and interview‑ready explanations.
track: llm-genai
updated: 2026-12-15
review: flagged
---
LLM inference optimisation bundles techniques that shrink latency and memory use while preserving output quality. Faster inference lowers serving cost, improves user experience, and enables deployment on limited hardware.

## Intuition  

Large language models consist of billions of parameters that must be multiplied by input activations at each transformer layer. The naïve approach runs the whole model on a single device, which quickly becomes a bottleneck: memory exceeds GPU capacity and the compute per token is high, leading to multi‑second response times.  

*Tensor parallelism* splits the weight matrices across multiple devices so each device handles a slice of the matrix multiply. The work is performed concurrently, reducing per‑token compute time roughly in proportion to the number of slices.  

*Quantisation* reduces the bit‑width of weights (and optionally activations) from 32‑bit floating point to 8‑bit, 4‑bit, or even binary representations. Smaller numbers mean less data movement and faster arithmetic on hardware that supports low‑precision kernels.  

*Sparsity* removes a fraction of weights permanently (structured sparsity) or temporarily (dynamic sparsity) so fewer multiply‑accumulate operations are needed. When the sparsity pattern aligns with hardware kernels, the effective FLOPs drop proportionally.  

Together these tricks let a model that would otherwise need a 40 GB GPU run on a cluster of 4 × 16 GB GPUs with comparable latency.

## How it works  

### Tensor parallelism  

1. **Partition weight matrix** `W ∈ R^{d_model × d_ff}` into `p` shards along the column dimension: `W = [W_1, …, W_p]`, each `W_i ∈ R^{d_model × (d_ff/p)}`.  
2. **Broadcast input activation** `x ∈ R^{d_model}` to all devices.  
3. **Local matmul** on device `i`: `y_i = x · W_i`.  
4. **All‑gather** the partial results `y_i` to form the full output `y = concat(y_1,…,y_p)`.  

The dominant cost per token is the local matmul, which scales as `O(d_model·d_ff/p)`. Communication cost is `O(d_model·d_ff/p)` for the all‑gather, but modern interconnects (NVLink, InfiniBand) keep this small relative to compute.

### Quantisation  

Static post‑training quantisation maps a float32 weight `w` to an integer `q` via a scale `s` and zero‑point `z`:  

`q = round(w / s) + z`,  with `s = (max(w) - min(w)) / (2^b - 1)` for `b`‑bit precision.  

During inference the dequantisation is fused into the matmul:  

`y = (x / s_x) · (q - z_w) * s_w`,  

where `s_x` is the activation scale. Modern kernels (e.g., cuBLASLt, QNNPACK) perform the integer multiply and accumulate directly, avoiding the explicit dequantisation step.

### Sparsity  

Structured sparsity removes entire rows or columns, preserving dense blocks that map efficiently to hardware. For a sparsity level `s` (e.g., 70 %), the effective FLOPs become `(1‑s)·FLOPs`.  

Implementation steps:  

1. **Prune** weight matrix `W` using magnitude‑based thresholding: keep the top `(1‑s)` fraction of absolute values.  
2. **Re‑order** rows/columns to form a block‑sparse layout (e.g., 4 × 4 blocks).  
3. **Compile** a sparse matmul kernel that skips zero blocks, often via libraries such as `torch.sparse` or custom CUDA kernels.  

### Combined latency model  

For a single transformer layer, approximate latency `L` per token:  

`L ≈ (C_compute / p) * (1‑s) / (speedup_quant) + C_comm`,  

where `C_compute` is the baseline compute time, `p` the tensor‑parallel degree, `s` sparsity, `speedup_quant` the factor from low‑precision kernels (≈2‑4× for 8‑bit, up to 8× for 4‑bit), and `C_comm` the communication overhead.

## Worked example  

Assume a 6 B‑parameter decoder (hidden size 4096, feed‑forward size 16384) serving one token per request.

| Technique | Baseline latency (ms) | Expected latency (ms) | Speed‑up |
|-----------|----------------------|-----------------------|----------|
| Single GPU, fp32 | 120 | – | – |
| Tensor parallel 4‑way, fp32 | 120 / 4 + 5 ≈ 35 | 35 | 3.4× |
| Add 8‑bit quantisation | 35 / 2.5 ≈ 14 | 14 | 8.6× |
| Add 70 % structured sparsity | 14 * (1‑0.7) ≈ 4.2 | 4.2 | 28.6× |

```python
import torch, torch.nn as nn

# tiny replica of a transformer feed‑forward block
class FFN(nn.Module):
    def __init__(self, d_model=4096, d_ff=16384):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w2(torch.relu(self.w1(x)))

# simulate 4‑way tensor parallelism by splitting weight columns
def tensor_parallel_forward(x, model, shards=4):
    w1_shards = torch.chunk(model.w1.weight, shards, dim=1)
    w2_shards = torch.chunk(model.w2.weight, shards, dim=0)

    # local matmuls
    y1_parts = [x @ w1 for w1 in w1_shards]
    y1 = torch.cat(y1_parts, dim=-1)
    y2_parts = [torch.relu(y1) @ w2 for w2 in w2_shards]
    return torch.cat(y2_parts, dim=-1)

# quantise to 8‑bit (per‑tensor)
def quantise_linear(linear):
    w = linear.weight.data
    scale = (w.max() - w.min()) / 255
    zero = torch.round(-w.min() / scale)
    q = torch.clamp(torch.round(w / scale) + zero, 0, 255).byte()
    linear.weight.data = q
    linear.scale = scale
    linear.zero = zero

model = FFN()
quantise_linear(model.w1)
quantise_linear(model.w2)

x = torch.randn(1, 4096)
out = tensor_parallel_forward(x, model, shards=4)
print(out.shape)
```

The script demonstrates column‑wise sharding and per‑tensor 8‑bit quantisation. On a real cluster each shard would run on a separate GPU; the latency reduction follows the table above.

## When to use it and trade‑offs  

| Scenario | Recommended technique(s) | Benefits | Drawbacks |
|----------|--------------------------|----------|-----------|
| Single high‑end GPU, memory‑constrained | 8‑bit or 4‑bit quantisation | Fits larger models, modest speed‑up | Possible quality loss, requires low‑precision kernels |
| Multi‑GPU server, latency‑critical API | Tensor parallelism + quantisation | Near‑linear scaling, strong speed‑up | Needs NCCL/GPUDirect, higher engineering complexity |
| Edge device or CPU inference | Structured sparsity + int8 quantisation | Minimal memory, fast on CPUs with sparse kernels | Sparse kernels less mature on CPUs, accuracy impact |
| Mixed‑precision training to inference pipeline | Quantisation after fine‑tuning | No extra training cost | May need calibration data to avoid drift |

## Common mistakes  

* **Assuming linear speed‑up** – Communication overhead and load imbalance can erode gains, especially beyond 8‑way parallelism.  
* **Quantising without calibration** – Direct min‑max scaling often hurts perplexity; a small calibration set improves scale selection.  
* **Applying unstructured sparsity** – Randomly zeroed weights do not map to efficient kernels; structured block sparsity is required for real speed‑ups.  
* **Neglecting KV‑cache size** – Parallelism that duplicates the KV cache across devices multiplies memory usage; shard the cache or use a shared memory pool.  
* **Mixing data‑parallel and tensor‑parallel incorrectly** – Over‑partitioning can cause gradient‑synchronisation bottlenecks during inference‑time fine‑tuning.

## How interviewers test this  

* **Typical question**: “Explain three ways to reduce LLM inference latency and the trade‑offs of each.”  
  *Strong answer*: defines tensor parallelism, quantisation, and sparsity; gives the key formula for latency; mentions communication cost, accuracy loss, and hardware support.  
* **Follow‑up**: “How would you combine tensor parallelism with 4‑bit quantisation on a 4‑GPU node?” – Expect discussion of sharding, per‑GPU quantisation scales, and NCCL all‑gather.  
* **Scenario question**: “Your service must serve 100 RPS on a single 16 GB GPU. Which optimisation would you pick and why?” – Look for cost‑benefit analysis, mention of KV‑cache, and possible fallback to off‑loading.  
* **Coding prompt**: “Write a PyTorch function that performs column‑wise tensor parallel forward for a linear layer.” – Evaluate correctness, use of `torch.chunk`, and awareness of device placement.  

Interviewers may also ask you to compare with alternatives such as pipeline parallelism or model off‑loading; a strong candidate will contrast the granularity and when each is appropriate.

## Frequently asked questions  

### How does tensor parallelism differ from pipeline parallelism?  
Tensor parallelism splits individual weight matrices across devices, enabling simultaneous computation of a single layer. Pipeline parallelism distributes whole layers across devices, so different tokens are processed in different stages; it reduces per‑layer memory but adds pipeline bubbles.

### Does quantisation always reduce model quality?  
Not always. Post‑training 8‑bit quantisation with proper calibration often preserves perplexity within 0.1 % of fp32. Aggressive 4‑bit or binary quantisation can degrade quality unless combined with fine‑tuning or mixed‑precision tricks.

### What hardware support is needed for sparse inference?  
GPUs with CUDA 11+ provide `cublasLt` sparse kernels; some CPUs have AVX‑512 VNNI for block‑sparse matmuls. Without native kernels, sparsity may not translate to speed‑up despite lower FLOPs.

### Can KV‑cache be sharded across tensor‑parallel devices?  
Yes. Each device stores the cache for the token positions it processes; during attention the relevant slices are gathered. Sharding reduces memory duplication but adds a small all‑gather step per token.

### How do I decide the sparsity level to apply?  
Start with 30‑50 % structured sparsity and measure latency vs. validation loss. Increase gradually until the accuracy drop exceeds an acceptable threshold (often <0.5 % perplexity increase).  

---  

*Related concepts*: [KV cache in LLM inference explained](/library/concepts/kv-cache/), [Model quantisation for LLMs](/library/concepts/model-quantisation-for-llms/), [Sparse attention mechanisms](/library/concepts/sparse-attention-mechanisms/).
