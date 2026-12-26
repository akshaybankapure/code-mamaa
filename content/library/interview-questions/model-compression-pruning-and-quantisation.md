---
title: Model Compression: Pruning and Quantisation
description: Learn key pruning and quantisation techniques, their latency‑accuracy trade‑offs, and interview‑ready questions for senior DL roles.
track: deep-learning
updated: 2026-12-25
review: flagged
---
Model compression is a frequent topic for senior ML engineer, LLM engineer, and data‑science leadership interviews. Candidates may be asked to explain basic concepts, evaluate trade‑offs on edge devices, or design a compression pipeline for a production model. Use this page to rehearse concise answers, anticipate deeper follow‑ups, and spot common pitfalls.

## What interviewers are looking for
- Clear definitions of **pruning** (structured vs unstructured) and **quantisation** (post‑training, quant‑aware, integer‑only).  
- Understanding of how each method changes weight distribution, memory footprint, and hardware latency.  
- Ability to quantify trade‑offs (e.g., FLOPs reduction vs top‑1 accuracy loss) and to choose a method based on deployment constraints.  
- Experience with tooling (PyTorch `torch.nn.utils.prune`, TensorRT INT8 calibration, ONNX quantisation).  
- Insight into interaction with other regularisation techniques (batch norm, dropout) and training tricks (knowledge distillation, mixed‑precision).  

## Interview questions and answers

### 1. What is model pruning and why is it useful?  
**Answer:** Pruning removes parameters that contribute little to the network’s output, reducing model size and inference FLOPs. Unstructured pruning zeroes individual weights based on a criterion such as magnitude; structured pruning removes whole channels, filters, or heads, preserving dense matrix operations and yielding actual speed‑up on hardware. The primary benefit is lower memory bandwidth and latency, especially on edge devices, while often retaining most of the original accuracy after fine‑tuning.  
**Follow-up:** How does pruning affect batch‑normalisation statistics?

### 2. Contrast unstructured and structured pruning. When would you prefer one over the other?  
**Answer:** Unstructured pruning yields higher sparsity percentages but requires sparse kernels or specialized libraries to realise speed gains; otherwise the model remains dense in memory. Structured pruning aligns with the underlying hardware by removing entire convolutional filters, attention heads, or fully‑connected rows, so dense linear algebra libraries can exploit the reduced dimensions directly. Choose unstructured pruning when maximum parameter reduction is needed and the deployment platform supports sparse acceleration (e.g., NVIDIA Ampere’s sparse tensor cores). Opt for structured pruning when the target hardware lacks sparse support or when you need predictable latency.  
**Follow-up:** What impact does structured pruning have on the model’s receptive field in a CNN?

### 3. Explain magnitude‑based pruning and a more sophisticated alternative.  
**Answer:** Magnitude‑based pruning ranks weights by absolute value and removes the lowest‑magnitude fraction, assuming small weights have limited influence. A more sophisticated method is **gradient‑based pruning**, which uses the first‑order Taylor expansion of loss with respect to each weight: `ΔL ≈ w * ∂L/∂w`. We prune weights with the smallest product of magnitude and gradient, capturing both size and sensitivity. Gradient‑based pruning often preserves accuracy better at higher sparsity levels because it accounts for the loss landscape.  
**Follow-up:** How would you integrate gradient‑based pruning into a training loop without excessive overhead?

### 4. What is the difference between one‑shot pruning and iterative pruning?  
**Answer:** One‑shot pruning applies a mask once, typically at the end of training, and may fine‑tune briefly. Iterative pruning repeats the prune‑fine‑tune cycle multiple times, gradually increasing sparsity. Iterative pruning allows the network to recover after each pruning step, often achieving higher sparsity with less accuracy loss because the optimizer can re‑allocate importance to remaining weights. However, it incurs higher training cost.  
**Follow-up:** Describe a schedule you might use for iterative pruning to reach 80 % sparsity.

### 5. Define post‑training quantisation (PTQ) and quantisation‑aware training (QAT).  
**Answer:** PTQ converts a trained float‑32 model to lower‑precision (e.g., INT8) using a calibration dataset to estimate activation ranges, without modifying the training process. It is fast but can cause noticeable accuracy drops for models sensitive to rounding errors. QAT simulates quantisation during forward and backward passes by inserting fake‑quantisation nodes; the model learns weights that are robust to quantisation noise. QAT typically recovers most of the PTQ loss, at the cost of additional training epochs.  
**Follow-up:** When would you choose PTQ over QAT for a transformer‑based language model?

### 6. List the common quantisation granularity levels and their hardware implications.  
**Answer:**  
- **Tensor‑level (per‑tensor) quantisation:** a single scale and zero‑point per weight or activation tensor; simplest, supported on most CPUs/GPUs, but coarse.  
- **Channel‑wise (per‑channel) quantisation:** separate scales per output channel (e.g., per‑filter for conv layers); improves accuracy for convolutional layers and is widely supported on GPUs and NPUs.  
- **Weight‑only vs activation‑only quantisation:** weight‑only INT8 often yields modest speed‑up with minimal accuracy loss; full INT8 (weights + activations) maximises latency reduction but may need calibration.  
Hardware such as TensorRT, ARM NN, and Apple Neural Engine prefers per‑channel weight quantisation because it aligns with vectorised MAC units.  
**Follow-up:** How does per‑channel quantisation affect the memory layout of weight tensors?

### 7. How does model pruning interact with batch normalisation layers?  
**Answer:** Batch‑norm parameters (scale γ and shift β) are learned per channel. When a channel is pruned, its associated γ, β, running mean, and variance become obsolete and must be removed to keep the graph consistent. Moreover, pruning can disturb the statistics that batch‑norm tracks, so after pruning it is common to recompute running statistics by a short forward pass on a subset of data or to fine‑tune with a small learning rate. Failure to update these statistics can cause a sudden accuracy drop.  
**Follow-up:** Would you freeze batch‑norm parameters during fine‑tuning after pruning? Why or why not?

### 8. A client reports a 30 % latency reduction after applying 70 % unstructured pruning, but the accuracy dropped by 4 %. What steps would you take to improve the trade‑off?  
**Answer:** First, verify that the hardware actually exploits sparsity; if not, switch to structured pruning to gain real speed‑up. Next, experiment with a hybrid approach: apply structured pruning to the most compute‑heavy layers (e.g., 3×3 conv filters) while keeping unstructured pruning elsewhere. Follow with a short QAT phase to make the model robust to any quantisation needed for the target device. Finally, use knowledge distillation, training the pruned model to mimic the logits of the original network, which often recovers several accuracy points without additional parameters.  
**Follow-up:** How would you measure whether the latency gain is due to reduced FLOPs or better cache utilisation?

### 9. Describe how you would calibrate an INT8 model for a vision transformer on a mobile GPU.  
**Answer:** Use a representative dataset that matches the deployment distribution (e.g., 500‑1000 images). Run a forward pass through the float model to collect per‑tensor min/max statistics for activations, applying a symmetric or asymmetric quantisation scheme as supported by the GPU. For the transformer’s attention scores, prefer per‑channel quantisation on the projection matrices to preserve dynamic range. After calibration, run a validation pass to check top‑1 accuracy; if loss exceeds a threshold (e.g., 1 %), switch to QAT for a few epochs, freezing the embedding layer to retain token semantics.  
**Follow-up:** What challenges arise when calibrating the softmax output of a transformer’s final layer?

### 10. Explain the concept of **mixed‑precision training** and its relevance to model compression.  
**Answer:** Mixed‑precision training uses FP16 (or bfloat16) for most tensor operations while keeping a master copy of weights in FP32 to preserve numerical stability. This reduces memory bandwidth and speeds up matrix multiplications on GPUs with Tensor Cores. Although not a compression technique per se, mixed‑precision lowers the effective model size during training and often produces a model that quantises more gracefully to INT8 because the weight distribution is already centred around a narrower dynamic range. It also enables larger batch sizes, which can improve the robustness of subsequent pruning or quantisation steps.  
**Follow-up:** How would you modify the loss scaling strategy if you plan to prune the model after mixed‑precision training?

### 11. Design a compression pipeline for a speech‑recognition model that must run under 50 ms on a CPU with 2 GB RAM.  
**Answer:**  
1. **Baseline profiling** to identify latency hotspots (typically the first few convolutional blocks and the final fully‑connected decoder).  
2. **Structured channel pruning** on convolutional layers, targeting a 40 % reduction in output channels while preserving the stride pattern.  
3. **Quantisation‑aware training** to INT8 for both weights and activations, using per‑channel scales for conv layers and per‑tensor scales for the RNN/Transformer blocks.  
4. **Knowledge distillation**: train the pruned‑quantised student to mimic the logits of the original model, using a temperature of 2 to soften the distribution.  
5. **Post‑training fine‑tuning** for 3–5 epochs with a low learning rate (e.g., 1e‑4) and weight decay to stabilise the quantised weights.  
6. **Benchmark** on the target CPU, measuring both memory usage and end‑to‑end latency; iterate on pruning ratio if the 50 ms budget is not met.  
**Follow-up:** Which part of the pipeline would you adjust first if the model exceeds the RAM limit?

### 12. How does pruning affect the model’s capacity to generalise, and what regularisation techniques can mitigate negative effects?  
**Answer:** Pruning reduces the effective hypothesis space, which can act as an implicit regulariser and sometimes improve generalisation if the original model was over‑parameterised. However, aggressive pruning may also remove useful features, leading to under‑fitting. To mitigate this, combine pruning with **dropout** (or its Bayesian interpretation) to maintain stochasticity during fine‑tuning, and apply **label smoothing** to soften the target distribution, making the model less sensitive to the exact parameter values that survive pruning. Additionally, a modest **weight decay** during fine‑tuning helps keep remaining weights small and stable.  
**Follow-up:** Would you increase or decrease dropout probability after pruning? Explain.

### 13. What are the limitations of integer‑only quantisation for transformer models, and how can they be addressed?  
**Answer:** Integer‑only quantisation struggles with the softmax and layer‑norm operations because they involve exponentials and division, which are sensitive to quantisation error. The dynamic range of attention scores can be large, causing overflow or underflow in INT8. Mitigation strategies include: (1) keeping the softmax computation in FP32 while quantising surrounding linear layers; (2) using **dynamic quantisation** for the attention scores, which recomputes scales per token; (3) applying **QAT** with fake‑quant nodes that model the integer arithmetic for softmax, allowing the network to adapt its weight distribution; and (4) calibrating with a larger, more diverse dataset to capture extreme activation values.  
**Follow-up:** How does per‑token dynamic quantisation impact inference latency on a CPU?

### 14. Compare the trade‑offs between **knowledge distillation** and **model pruning** for reducing model size.  
**Answer:** Knowledge distillation creates a smaller student network that learns from the teacher’s softened logits, allowing architectural changes (e.g., fewer layers) and often preserving accuracy better than pruning the same architecture. Pruning retains the original architecture, which simplifies deployment but may require sparse kernels or structured removal to achieve speed‑up. Distillation can achieve higher compression ratios with less accuracy loss, but it needs a separate training phase and a well‑chosen student design. Pruning is quicker to apply to an existing model and integrates naturally with QAT. The choice depends on whether you can afford extra training time and whether the deployment environment supports sparse computation.  
**Follow-up:** In what scenario would you combine both techniques, and why?

### 15. A model shows a sudden accuracy drop after converting to INT8, despite successful calibration. What debugging steps would you take?  
**Answer:**  
1. **Verify activation ranges:** Re‑run calibration with a larger dataset; check for out‑liers that may have been missed.  
2. **Inspect per‑channel scales:** Ensure that channels with near‑zero variance are not assigned extreme scales, which can cause overflow.  
3. **Run layer‑wise sensitivity analysis:** Quantise one layer at a time to isolate the problematic operation (often softmax or layer‑norm).  
4. **Check for unsupported ops:** Some custom kernels may fall back to FP32, creating mismatched data types that cause casting errors.  
5. **Apply QAT** for the identified layers to let the network adapt to quantisation noise.  
6. **Consider mixed‑precision**: keep critical layers (e.g., final classifier) in FP16 while the rest remain INT8.  
**Follow-up:** How would you use a small validation set to decide whether to revert to PTQ or switch to QAT?

## Red flags in answers
- Claiming that unstructured pruning always speeds up inference on any hardware.  
- Stating that quantisation never harms accuracy; ignoring model‑specific sensitivity.  
- Mixing up per‑tensor and per‑channel scales, or suggesting per‑channel quantisation for activations without hardware support.  
- Ignoring the need to recompute batch‑norm statistics after pruning.  
- Suggesting to prune without a fine‑tuning step, which leads to unrealistic accuracy expectations.  
- Over‑generalising that mixed‑precision training replaces the need for quantisation.  
- Failing to mention calibration data size or the role of QAT when PTQ accuracy is insufficient.  
- Proposing knowledge distillation without defining a student architecture or loss formulation.
