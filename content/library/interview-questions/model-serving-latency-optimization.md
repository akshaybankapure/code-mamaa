---
title: Model Serving Latency Optimization
description: Learn how to answer senior ML system design interview questions on batching, quantisation, and hardware acceleration for low‑latency model serving.
track: ml-system-design
updated: 2026-12-27
review: flagged
---
Model serving latency is a common focus for senior ML engineers, platform engineers, and LLM‑product leads. Interview depth ranges from basic concepts of request batching to designing a quantised, GPU‑accelerated pipeline that satisfies strict SLA windows. Use this page to rehearse concise answers, anticipate follow‑ups, and spot red‑flags.

## What interviewers are looking for
- Clear understanding of the latency budget and where inference time dominates.  
- Ability to quantify trade‑offs between throughput and per‑request latency when batching.  
- Knowledge of quantisation schemes, their impact on accuracy and hardware support.  
- Experience with hardware‑specific optimisations (GPU kernels, TensorRT, ONNX Runtime, CPU SIMD).  
- System‑level thinking: how batching, model size, and accelerator choice interact with scaling and cost.  

## Interview questions and answers

### 1. What is the difference between request‑level latency and batch‑level throughput, and why does it matter for SLA design?  
A strong candidate explains that request‑level latency is the time from a single client request arriving to the response being returned, while batch‑level throughput measures how many inputs can be processed per second when the model handles multiple inputs together. Batching improves hardware utilisation and reduces average compute time per token, but it adds queuing delay, increasing tail latency. SLA design must balance the two: for interactive services the 95th‑percentile latency is critical, whereas offline pipelines can optimise for throughput.  

**Follow-up:** How would you choose an optimal batch size given a 50 ms 99th‑percentile latency target?

### 2. Describe two common quantisation techniques for inference and their typical impact on model size and latency.  
Answer: (1) Post‑training static quantisation maps FP32 weights and activations to INT8 using calibration data; it reduces model size by ~4× and can speed up CPU inference by 2‑3× with minimal accuracy loss (<1 % for most CNNs). (2) Quantisation‑aware training (QAT) simulates INT8 arithmetic during training, allowing the model to adapt and often retain near‑FP32 accuracy even at INT8, which is essential for LLMs where static quantisation may degrade quality. Both techniques rely on hardware that supports integer arithmetic, such as TensorRT or ONNX Runtime‑CPU.  

**Follow-up:** When would you prefer QAT over post‑training quantisation for a transformer model?

### 3. How does dynamic batching differ from static batching, and what are the pros and cons in a production service?  
Dynamic batching aggregates incoming requests on‑the‑fly up to a time or size threshold, enabling higher utilisation without a fixed batch window. It reduces average latency compared to static batches that wait for a full batch before processing. However, dynamic batching adds complexity in the request scheduler and may produce variable batch sizes, complicating performance prediction. It is well‑suited to services with bursty traffic where latency budgets are modest (e.g., <30 ms).  

**Follow-up:** What metrics would you monitor to tune the dynamic batching thresholds?

### 4. Explain how TensorRT or ONNX Runtime can accelerate transformer inference on GPUs.  
Both frameworks compile the model into a graph of highly optimised kernels, fuse operations (e.g., MatMul + Add + Softmax), and apply layer‑wise precision casting (FP16 or INT8). TensorRT also uses kernel auto‑tuning to select the best block size for the target GPU, reducing kernel launch overhead. The result is lower memory bandwidth usage and higher FLOP utilisation, often cutting latency by 30‑50 % compared to raw PyTorch.  

**Follow-up:** How would you verify that the accelerated model still meets the original accuracy requirements?

### 5. A client reports occasional latency spikes up to 200 ms, while the average latency is 40 ms. What debugging steps would you take?  
First, instrument the serving stack to capture per‑stage timestamps (network, queue, batch formation, kernel execution). Identify whether spikes correlate with larger batch sizes or CPU‑GPU synchronization delays. Check for GC pauses or CPU contention, and review the dynamic batching timeout. Use a profiler (e.g., Nsight Systems) to see kernel occupancy; low occupancy may indicate sub‑optimal batch sizes. Finally, simulate load with a traffic generator to reproduce spikes and adjust batching or resource allocation accordingly.  

**Follow-up:** How could you redesign the system to make latency more deterministic?

### 6. When would you choose model parallelism over data parallelism for latency‑critical serving?  
Model parallelism splits a single inference request across multiple devices (e.g., pipeline parallelism for a 175 B LLM), enabling the model to fit in memory when a single accelerator cannot hold it. It adds inter‑device communication latency, which is usually undesirable for low‑latency serving. Therefore, model parallelism is only justified when the model size exceeds the memory of the fastest device and the latency budget can accommodate the extra transfer cost. For most latency‑critical APIs, a sharded but replicated model on a single high‑memory GPU is preferred.  

**Follow-up:** What techniques can reduce the communication overhead in pipeline parallelism?

### 7. How does INT4 quantisation differ from INT8, and what hardware support is required?  
INT4 reduces weight precision to 4 bits, halving memory bandwidth again relative to INT8 and potentially doubling throughput on accelerators that expose 4‑bit matrix multiply units (e.g., NVIDIA Hopper Tensor Cores). Accuracy loss is larger; QAT is usually mandatory, and calibration must be more aggressive. Hardware must expose native INT4 kernels; otherwise, emulation via bit‑packing leads to negligible speed gains.  

**Follow-up:** Give an example of a workload where INT4 is acceptable and one where it is not.

### 8. Design a serving architecture that meets a 20 ms 99th‑percentile latency SLA for a 2‑billion‑parameter transformer on a single GPU.  
Start with a quantised (INT8) model exported to ONNX, then compile with TensorRT using FP16‑to‑INT8 kernels. Deploy behind a dynamic‑batching inference server (e.g., Triton) with a maximum batch latency of 5 ms and a batch size ceiling of 8 tokens per request. Pin the server process to dedicated CPU cores to avoid OS jitter, and enable CUDA streams for asynchronous kernel launches. Monitor GPU utilisation; if utilisation falls below 70 %, consider replica scaling with a load balancer that respects the latency budget.  

**Follow-up:** How would you adapt the design if the traffic pattern shifted to many short queries per second?

### 9. What are the trade‑offs between using FP16 versus INT8 for a vision‑LLM pipeline that must run on an edge device?  
FP16 retains more numeric range, preserving model quality for tasks sensitive to subtle activation differences (e.g., fine‑grained image captioning). It typically requires less engineering effort than INT8 because most edge GPUs support FP16 natively. INT8 offers higher memory savings and lower power consumption, but may need QAT and careful calibration to avoid hallucinations. On devices lacking strong FP16 support, INT8 may be the only viable path.  

**Follow-up:** How would you evaluate whether the quality drop is acceptable for the product?

### 10. Explain how you would use the “Inference Latency Optimisation Techniques” cheat sheet to prioritize improvements.  
First, benchmark the baseline latency and identify the dominant component (e.g., kernel execution, data transfer, queuing). The cheat sheet lists techniques ordered by typical impact: (1) quantisation, (2) kernel fusion, (3) dynamic batching, (4) hardware‑specific libraries, (5) model pruning. Prioritise the first technique that addresses the bottleneck; for example, if kernel execution dominates, apply TensorRT fusion before moving to pruning. Iterate measurement after each change to ensure the improvement outweighs any accuracy loss.  

**Follow-up:** Which metric would you use to decide when to stop optimising?

### 11. How does structured pruning differ from unstructured pruning, and why is it more suitable for latency reduction?  
Structured pruning removes entire channels, heads, or layers, producing a smaller dense tensor that hardware can execute without sparse kernels. This leads to actual reductions in FLOPs and memory bandwidth, directly lowering latency. Unstructured pruning creates sparsity at the weight level, which often requires specialized sparse matrix libraries to realise speedups; otherwise, the dense compute kernels still process zero values, offering little latency benefit.  

**Follow-up:** Provide a brief code example using PyTorch to prune a transformer’s feed‑forward dimension.  

```python
import torch.nn.utils.prune as prune
for layer in model.encoder.layers:
    prune.ln_structured(layer.linear1, name="weight", amount=0.3, n=2, dim=0)  # prune 30% of neurons
```

### 12. A model served on CPU meets the latency SLA only when the batch size is 1. What hardware‑level changes could you suggest?  
Enable AVX‑512 or NEON SIMD extensions via a compiled runtime (e.g., ONNX Runtime‑CPU with `--use_cpu` flag). Switch to INT8 inference if the CPU supports VNNI (Intel) or dot‑product instructions (ARM). Consider using a lightweight inference engine like TVM that can generate tuned kernels for the target CPU. If the CPU has multiple cores, enable intra‑op parallelism to process different heads concurrently, but keep batch size 1 to avoid queuing.  

**Follow-up:** How would you measure the effect of SIMD acceleration on latency?

### 13. Discuss how you would incorporate latency‑aware loss during model fine‑tuning.  
Introduce a regularisation term that penalises the expected compute cost, e.g., `L_total = L_task + λ * E[latency(batch)]`. Estimate latency using a proxy such as the number of FLOPs or a differentiable surrogate (e.g., sum of layer‑wise latency tables). During fine‑tuning, the optimizer balances accuracy against the latency budget, encouraging the model to learn more efficient attention patterns or smaller hidden dimensions. This approach is useful when the final deployment hardware is known and latency constraints are strict.  

**Follow-up:** What are the challenges of differentiating through actual hardware latency?

### 14. How would you handle a sudden increase in request volume that threatens to breach the latency SLA?  
Scale horizontally by adding replica instances behind a latency‑aware load balancer that routes based on current queue depth. Enable auto‑scaling thresholds tied to 95th‑percentile latency rather than CPU utilisation. Temporarily increase the maximum batch size to boost throughput, accepting a modest rise in average latency while keeping the tail within SLA. If scaling is insufficient, fall back to a distilled version of the model with lower compute cost for high‑load periods.  

**Follow-up:** What monitoring alerts would you set up to trigger the scaling policy?

### 15. Compare the impact of batch‑norm vs layer‑norm in transformer inference latency on GPUs.  
Batch‑norm requires per‑batch statistics, introducing extra reduction operations that can become a bottleneck when batch sizes are small, as in latency‑critical serving. Layer‑norm computes statistics per sample, avoiding inter‑sample communication and thus scaling better with small batches. Consequently, layer‑norm is preferred in transformer architectures for inference because it adds negligible overhead and maintains consistent latency regardless of batch size.  

**Follow-up:** Cite a scenario where batch‑norm might still be advantageous during inference.

## Red flags in answers
- Claiming that quantisation always improves latency without mentioning hardware support or accuracy trade‑offs.  
- Suggesting static large batches for an interactive service, ignoring tail‑latency impact.  
- Confusing model parallelism with data parallelism and recommending it for low‑latency single‑request serving.  
- Ignoring the need for profiling; offering only theoretical speed‑ups without measurement plans.  
- Overstating the benefits of unstructured pruning for latency without acknowledging the need for sparse kernels.  
- Providing vague statements like “just use a faster GPU” without discussing cost, scaling, or software stack changes.
