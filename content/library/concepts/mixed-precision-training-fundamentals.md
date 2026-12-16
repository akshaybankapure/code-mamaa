---
title: Mixed‑precision training fundamentals
description: Learn mixed‑precision training fundamentals, including FP16/FP32 casting, loss scaling, hardware support, trade‑offs and interview tips.
track: deep-learning
updated: 2026-12-13
review: passed
---
Mixed‑precision training uses 16‑bit floating‑point (FP16) arithmetic for most tensor operations while keeping a 32‑bit master copy of weights. It reduces memory bandwidth and speeds up computation on modern GPUs, enabling larger batch sizes or models without sacrificing final accuracy when applied correctly.

## Intuition

Deep learning workloads are dominated by matrix multiplications and convolutions, which are **compute‑bound** on modern GPUs equipped with Tensor Cores. FP16 halves the amount of data moved per operation, allowing the same hardware to process roughly twice as many elements per second. The main obstacle is the reduced dynamic range of FP16: the smallest positive **normal** value is ~6 e‑5 and the largest finite value is ~6.55 e4. Gradients that would be representable in FP32 can underflow to zero or overflow to infinity, breaking training. Loss scaling mitigates this by multiplying the loss (and consequently all gradients) by a constant factor before back‑propagation, then **dividing the gradients** by the same factor before the optimizer step. The result is that small gradients are lifted into the FP16 representable range while large values stay within bounds.

## How it works

1. **Model definition**  
   - Parameters are stored in FP32 (`W_fp32`).  
   - A shadow copy in FP16 (`W_fp16 = W_fp32.cast('float16')`) is used for forward and backward passes (often created on‑the‑fly).

2. **Forward pass**  
   - Most activations, weights, and intermediate results are computed in FP16.  
   - Operations such as convolutions, GEMMs, and many element‑wise functions use the GPU’s Tensor Cores (or equivalent) which expect FP16 inputs and produce FP16 outputs.  
   - Numerically sensitive kernels (e.g., loss computation, softmax, reductions, batch‑norm statistics) are kept in FP32.

3. **Loss scaling**  
   - Choose a scalar `S` (e.g., 2⁸ = 256 for static scaling).  
   - Compute scaled loss `L_s = S * L`.  
   - Back‑propagate `L_s`; all gradients become `g_s = S * g`.

4. **Backward pass**  
   - Gradients are **computed** in FP16 but are **accumulated** in FP32 (`g_s_fp32`).  
   - Before the optimiser step, convert to FP32 and unscale: `g_fp32 = g_s_fp32 / S`.

5. **Optimizer step**  
   - Apply the optimiser (Adam, SGD, etc.) on the FP32 master weights using `g_fp32`.  
   - Update `W_fp32`.  
   - Cast the updated weights back to FP16 for the next iteration: `W_fp16 = W_fp32.cast('float16')`.

6. **Dynamic loss scaling (optional)**  
   - After each iteration, check for NaNs or infinities in `g_fp32`.  
   - If detected, halve `S` and discard the update.  
   - If no overflow for *N* consecutive steps (e.g., *N* = 2000), double `S` up to a predefined maximum.

**Key formulas**

- `W_fp16 = cast_fp16(W_fp32)`  
- `L_s = S * L`  
- `g_s_fp16 = backward(L_s)` (computed in FP16)  
- `g_fp32 = cast_fp32(g_s_fp16) / S`  
- `W_fp32 ← optimiser(W_fp32, g_fp32)`  

The optimiser itself remains unchanged; only the representation of its inputs varies.

## Worked example

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Simple two‑layer MLP
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
).cuda()

# FP32 master weights (the same objects that the optimizer will update)
master_params = [p.clone().detach().float().requires_grad_() for p in model.parameters()]

optimizer = optim.Adam(master_params, lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# AMP utilities
scaler = torch.cuda.amp.GradScaler(init_scale=2**8)   # static or dynamic scaling

for xb, yb in dataloader:          # xb: [batch, 784], yb: [batch]
    xb = xb.cuda()
    yb = yb.cuda()

    optimizer.zero_grad()
    # Forward in mixed precision
    with torch.cuda.amp.autocast():
        logits = model(xb.half())          # model parameters are still FP32; autocast casts them
        loss = loss_fn(logits, yb)         # loss is computed in FP32 inside autocast

    # Scale loss, backward, and unscale automatically
    scaler.scale(loss).backward()

    # Copy FP16 grads (now in master_params) to the FP32 master weights
    # (AMP already keeps the grads in FP32 after unscaling)
    for mp, p in zip(master_params, model.parameters()):
        if p.grad is not None:
            mp.grad = p.grad.clone()       # grads are already FP32

    scaler.step(optimizer)
    scaler.update()
```

The snippet demonstrates **automatic mixed‑precision** with dynamic loss scaling via `torch.cuda.amp`. On GPUs with Tensor Cores (e.g., NVIDIA Ampere), the forward and backward matrix multiplications run in FP16, while the optimiser receives clean FP32 gradients.

## When to use it and trade‑offs

| Situation                               | Benefits of mixed precision                              | Potential downsides                                          |
|----------------------------------------|----------------------------------------------------------|--------------------------------------------------------------|
| Large vision or language models         | Up to ~2× speed, ~50 % memory reduction                     | Requires careful loss‑scale tuning; some ops may need FP32 |
| Limited GPU memory (e.g., 8 GB cards)   | Fit bigger batch or deeper network                       | Slightly higher code complexity                             |
| Training with batch‑norm or layer‑norm   | No change; these layers already use FP32 accumulators    | None if framework handles it automatically                   |
| Inference‑only workloads                | Often unnecessary; FP16 inference suffices without scaling | May need post‑training quantisation for further gains        |

Mixed precision is generally advantageous when the hardware provides dedicated FP16 compute (Tensor Cores, AMD Matrix Cores). If the GPU lacks such units, the speed gain disappears and FP16 may even be slower due to extra casting.

## Common mistakes

1. **Casting everything to FP16** – Some kernels (e.g., reduction for loss, softmax) are numerically unstable in FP16. Keep loss computation and softmax in FP32 (or use `autocast`).  
2. **Using a fixed loss‑scale that is too low** – Gradients remain tiny, leading to slower convergence. Start with 2⁸–2¹⁶ and adjust dynamically.  
3. **Neglecting master weights** – Updating FP16 weights directly causes accumulation error; always keep an FP32 master copy.  
4. **Forgetting to clear FP16 gradients** – `optimizer.zero_grad()` only clears FP32 grads; you must also zero the FP16 buffers (`model.zero_grad()`).  
5. **Mixing FP16 with custom CUDA kernels** – Custom ops may not support FP16, causing runtime errors or silent precision loss.

## How interviewers test this

*Typical question*: “Explain mixed‑precision training. Why do we need loss scaling?”  
A strong answer mentions FP16 memory/computation benefits, the limited dynamic range, and how scaling prevents underflow. Follow‑up may ask for the algorithmic steps or a code sketch; cite the master‑weight pattern and dynamic scaling logic.

*System design angle*: “When would you enable mixed precision on a multi‑GPU training job?” – Expect discussion of GPU architecture, batch‑size constraints, and impact on communication overhead (FP16 reduces all‑reduce payload).

*Debugging scenario*: “Your training diverges after switching to FP16. What do you check?” – Look for NaNs in gradients, verify loss‑scale, ensure loss and softmax stay in FP32, and confirm that the optimiser receives FP32 grads.

Interviewers may also probe related concepts such as gradient clipping, batch normalisation, or optimiser hyperparameters; be ready to connect loss scaling with stable Adam updates.

## Frequently asked questions

### How does loss scaling differ from gradient clipping?

Loss scaling multiplies the loss to keep gradients within FP16’s representable range, while gradient clipping truncates large gradients to avoid exploding updates. Both can be used together but address different numerical issues.

### Do I need to modify the model architecture for mixed precision?

No structural changes are required. However, layers that rely on high‑precision statistics (e.g., batch‑norm) should keep their internal accumulators in FP32, which most frameworks handle automatically.

### What is the role of Tensor Cores in mixed‑precision training?

Tensor Cores are specialised matrix units that accept FP16 inputs and produce FP16 results **with FP32 accumulation**. They deliver up to ~8× higher throughput than traditional FP32 cores, making mixed precision practically faster.

### Can I use mixed precision for inference only?

Yes. In inference you can drop loss scaling because there is no back‑propagation. Many libraries provide an `torch.cuda.amp.autocast` context that automatically selects FP16 where safe.

### How does dynamic loss scaling decide when to adjust the scale factor?

After each backward pass the framework checks for NaNs or infinities in the FP16 gradients. If any are found, the scale is halved and the step is discarded. If a configurable number of steps pass without overflow, the scale is doubled, up to a maximum limit. This adapts to varying gradient magnitudes during training.
