---
title: Convolutional Layer Parameter Counting
description: Learn to compute FLOPs and parameter counts for 2D/3D convolutions, covering stride, padding, groups, dilations, and practical rules of thumb for interview...
track: deep-learning
updated: 2027-01-02
review: passed
---
Convolutional layers dominate compute and memory budgets in vision models. This cheat sheet shows how to count parameters and multiply‑add FLOPs for 2‑D and 3‑D convolutions, handling stride, padding, groups, and dilation.

## Parameter count formula  

| Symbol | Meaning |
|--------|---------|
| `C_in` | input channels |
| `C_out`| output channels |
| `K`    | kernel size (scalar for square/cubic kernels, e.g. `K=3` for 3×3) |
| `D`    | depth of kernel for 3‑D (same as `K` if isotropic) |
| `G`    | number of groups (default 1) |
| `bias`| 1 if layer has bias, 0 otherwise (bias is added per output channel) |

**2‑D conv**: `params = (C_in / G) * C_out * K * K + bias * C_out`  
**3‑D conv**: `params = (C_in / G) * C_out * K * K * D + bias * C_out`

*Rule of thumb*: for standard (non‑grouped) layers `G=1`, so parameters scale linearly with `C_in * C_out * K^2` (or `K^3` for 3‑D).  

### When to use groups  
- Depthwise separable conv: `G = C_in`, `C_out = C_in * multiplier`. Great for mobile models.  
- Shallow group conv (e.g., ResNeXt): `1 < G < C_in` reduces parameters while preserving representational power.

## FLOPs (multiply‑add operations)  

Assume one multiply‑add = 2 FLOPs (common convention).  

| Symbol | Meaning |
|--------|---------|
| `H_out`, `W_out`, `D_out` | output spatial dimensions |
| `S`    | stride (scalar for isotropic stride) |
| `P`    | padding (does not affect FLOPs) |
| `dil`  | dilation (effective kernel = `K_eff = K + (K-1)*(dil-1)`) |

**Effective kernel size**: `K_eff = K + (K-1)*(dil-1)` (same for depth).  

**Output size** (floor division):  
`H_out = floor((H_in + 2*P - K_eff) / S) + 1`  
`W_out = floor((W_in + 2*P - K_eff) / S) + 1`  
`D_out = floor((D_in + 2*P - K_eff) / S) + 1` for 3‑D.

**FLOPs per output element**: `(C_in / G) * K_eff^2` for 2‑D, `(C_in / G) * K_eff^3` for 3‑D.  

**Total FLOPs**:  

- 2‑D: `FLOPs = 2 * H_out * W_out * C_out * (C_in / G) * K_eff^2`  
- 3‑D: `FLOPs = 2 * H_out * W_out * D_out * C_out * (C_in / G) * K_eff^3`

*Rule of thumb*: halving stride roughly quarters FLOPs, but doubles output channels to keep representational capacity, leaving FLOPs roughly unchanged.

## Compact Python helper  

```python
import numpy as np

def conv_stats(in_ch, out_ch, kernel, stride=1, pad=0,
               dilation=1, groups=1, bias=True,
               dim=2, in_shape=None):
    # effective kernel
    k_eff = kernel + (kernel-1)*(dilation-1)
    # output spatial dims if input shape provided
    if in_shape:
        out = [( (s + 2*pad - k_eff)//stride + 1) for s in in_shape]
    else:
        out = None
    # bias adds one term per output channel
    params = (in_ch//groups) * out_ch * (kernel**dim) + int(bias)*out_ch
    flops = 2 * out_ch * (in_ch//groups) * (k_eff**dim)
    if out:
        flops *= int(np.prod(out))
    return dict(params=params, flops=flops, out_shape=out)
```

Use `dim=3` for volumetric data, `in_shape=(H,W)` for 2‑D, `(D,H,W)` for 3‑D.

## Rules of thumb for interview answers  

- **Parameter scaling**: `params ∝ C_in * C_out * K^d` (d = 2 or 3).  
- **FLOP scaling**: `FLOPs ∝ H_out * W_out * (D_out) * C_out * C_in * K_eff^d`.  
- **Stride effect**: each stride‑2 reduces spatial size by ~4×, cutting FLOPs by ~4× if channels unchanged.  
- **Dilation effect**: increases receptive field without extra FLOPs; `K_eff` grows linearly with dilation.  
- **Groups**: divide both parameters and FLOPs by `G` for a given `C_out`.  

**Use groups when** you need a lightweight model (mobile, edge) or want to mimic a multi‑branch architecture (ResNeXt).  

**Use dilation when** you need a larger receptive field without down‑sampling (e.g., semantic segmentation).  

**Use bias=False** when the layer is followed by BatchNorm, as the bias is cancelled out. See [Batch normalization: why it works and when to use it](/library/concepts/batch-normalization-why-it-works/).

## Quick self-test  

- **Q1**: Params of a 3×3, stride‑1, non‑grouped 2‑D conv with 64 in‑, 128 out‑channels?  
  **A**: `64 * 128 * 3 * 3 + 128 = 73,856`.  
- **Q2**: FLOPs for the same layer on a 224×224 input (no padding)?  
  **A**: Output size = 222 × 222.  
  `FLOPs = 2 * 222 * 222 * 128 * 64 * 3 * 3 ≈ 7.27 GFLOPs`.  
- **Q3**: How does grouping with `G=32` change the FLOPs of the above layer?  
  **A**: FLOPs divided by 32 → ≈ 0.227 GFLOPs ≈ 227 MFLOPs.  
- **Q4**: Effective kernel size for a 3×3 kernel with dilation = 2?  
  **A**: `K_eff = 3 + (3‑1)*(2‑1) = 5`.  
- **Q5**: Output height for input 64, kernel = 3, stride = 2, padding = 1, dilation = 1?  
  **A**: `floor((64+2*1-3)/2)+1 = 32`.  

## Frequently asked questions  

### How do padding choices affect FLOPs?  
Padding only changes the output spatial dimensions; it does not add arithmetic inside the convolution kernel. Therefore FLOPs are computed with the padded output size, but the padding itself incurs no extra multiply‑adds.

### Why is bias often omitted after BatchNorm?  
BatchNorm subtracts the mean and scales by learned variance, effectively re‑centering the activations. Adding a bias before this operation is redundant, so most implementations set `bias=False`.  

### Does dilation increase FLOPs?  
No. Dilation expands the receptive field by inserting zeros between kernel elements, but the number of actual multiplications stays the same. Only the effective kernel size `K_eff` changes for output‑size calculation.

### When is a depthwise separable conv more efficient than a standard conv?  
Depthwise separable conv splits a full conv into a depthwise (group=`C_in`) followed by a pointwise (1×1) conv. Parameter count drops from `C_in*C_out*K^2` to `C_in*K^2 + C_in*C_out`, and FLOPs drop proportionally, making it ideal for mobile‑first architectures.
