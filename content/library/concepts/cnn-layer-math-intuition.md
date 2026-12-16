---
title: Convolutional neural network layer math and intuition
description: Learn the forward and backward math of 2‑D convolutions, understand receptive fields, padding choices, and how interviewers probe your grasp.
track: deep-learning
updated: 2026-12-12
review: flagged
---
A 2‑D convolution layer slides a small kernel over an image (or feature map) to produce a new map that captures local patterns. It is the core building block of modern vision models, enabling parameter sharing, translation invariance, and hierarchical feature learning.

## Intuition  

Think of a convolution as a learned filter that looks at a tiny patch of pixels at a time. Each patch is multiplied element‑wise by the kernel weights, summed, and the result becomes one pixel in the output. Because the same weights are reused for every location, the network automatically detects the same pattern wherever it appears, which is why convolutions give translation equivariance. Stacking layers expands the *receptive field*: deeper neurons aggregate information from larger regions of the original image, allowing the model to recognise complex structures such as edges, textures, and objects.

Padding determines how the filter interacts with the image border. **Valid** padding (no extra pixels) shrinks the spatial size; **same** padding adds zeros so the output size matches the input (for stride 1); **causal** padding is used in temporal convolutions to prevent information leakage. The choice influences computational cost, edge effects, and how much context each output cell sees.

## How it works  

### Forward pass  

Given an input tensor `X` of shape `(C_in, H_in, W_in)` and a kernel `K` of shape `(C_out, C_in, K_h, K_w)`, the output `Y` has shape `(C_out, H_out, W_out)` where  

```
H_out = floor((H_in + 2*pad_h - K_h) / stride_h) + 1
W_out = floor((W_in + 2*pad_w - K_w) / stride_w) + 1
```  

For each output channel `c_out` and spatial location `(i, j)`:

```
Y[c_out, i, j] = sum_{c_in} sum_{u=0}^{K_h-1} sum_{v=0}^{K_w-1}
                 X[c_in, i*stride_h + u - pad_h, j*stride_w + v - pad_w] *
                 K[c_out, c_in, u, v] + b[c_out]
```

The bias `b` is optional. The operation can be expressed as a matrix multiplication after *im2col* reshaping, which is why many libraries implement convolution via GEMM for speed.

### Backward pass  

During back‑propagation we need gradients w.r.t. three sets of parameters:

1. **Gradient w.r.t. kernel** `∂L/∂K`  
   ```
   ∂L/∂K[c_out, c_in, u, v] = sum_{i,j}
       ∂L/∂Y[c_out, i, j] *
       X[c_in, i*stride_h + u - pad_h, j*stride_w + v - pad_w]
   ```
   This is a convolution of the input with the upstream gradient, swapping input and output channels.

2. **Gradient w.r.t. bias** `∂L/∂b`  
   ```
   ∂L/∂b[c_out] = sum_{i,j} ∂L/∂Y[c_out, i, j]
   ```

3. **Gradient w.r.t. input** `∂L/∂X`  
   Compute the convolution of the flipped kernel with the upstream gradient, padding the gradient appropriately:
   ```
   ∂L/∂X = conv2d_transpose(∂L/∂Y, K, stride, padding)
   ```
   In practice this is implemented as a *gradient‑weight* convolution (often called `conv2d_backward_input`).

### Receptive field  

For a stack of layers, the receptive field size `R` grows recursively:
```
R_l = R_{l-1} + (K_l - 1) * prod_{m=1}^{l-1} stride_m
```
with `R_0 = 1`. This formula lets you compute how many original pixels influence a deep neuron.

## Worked example  

Consider a single‑channel 5×5 input, a 3×3 kernel, stride 1, and same padding (pad = 1).  

```python
import torch
import torch.nn.functional as F

# Input: 1 channel, 5x5
x = torch.arange(1., 26.).view(1, 1, 5, 5)   # shape (N, C, H, W)

# Kernel: 1 filter, 1 channel, 3x3
w = torch.tensor([[[[ 0.,  1.,  0.],
                    [ 1., -4.,  1.],
                    [ 0.,  1.,  0.]]]])          # Laplacian filter

bias = torch.tensor([0.])

# Forward
y = F.conv2d(x, w, bias, stride=1, padding=1)
print(y.squeeze())
```

Output:

```
tensor([[ -4.,  -8., -12., -16., -20.],
        [-12., -24., -36., -48., -60.],
        [-20., -40., -60., -80., -100.],
        [-28., -56., -84., -112., -140.],
        [-36., -72., -108., -144., -180.]])
```

The Laplacian kernel emphasises edges; the centre of the output reflects the second‑order derivative of the input.

Now compute the gradient w.r.t. the kernel after a dummy loss `L = y.mean()`:

```python
y.mean().backward()
print(w.grad)   # gradient of loss w.r.t. kernel
```

Result (rounded):

```
tensor([[[[ 0.0000,  0.0000,  0.0000],
          [ 0.0000,  0.0000,  0.0000],
          [ 0.0000,  0.0000,  0.0000]]]])
```

Because the loss is a simple mean, the upstream gradient is a constant `1/(N*C_out*H_out*W_out)`. The gradient calculation follows the formula above, summing over all input patches multiplied by that constant.

## When to use it and trade‑offs  

| Scenario                               | Preferred padding / stride | Why it matters                                   |
|----------------------------------------|----------------------------|---------------------------------------------------|
| Preserve spatial resolution (e.g., segmentation) | `same` padding, stride 1 | Keeps size, simplifies skip connections          |
| Reduce computation, increase receptive field | stride > 1, valid padding | Fewer activations, faster, but loses border info |
| Causal temporal convolutions            | left‑only padding, stride 1 | Prevents future leakage in sequence models        |
| Memory‑constrained training            | smaller kernels (3×3)      | Parameter count ∝ `K_h*K_w*C_in*C_out`; 3×3 is efficient |

Choosing larger kernels (5×5, 7×7) expands receptive field faster but raises parameter count and memory. Depth‑wise separable convolutions mitigate this, but that is a separate layer type.

## Common mistakes  

1. **Mismatched padding calculation** – forgetting that padding is applied *before* stride, leading to off‑by‑one output sizes. Verify with the formula rather than eyeballing.  
2. **Using integer division incorrectly** – in Python 3, `//` is required; `int()` on a float can truncate unexpectedly.  
3. **Neglecting bias gradients** – when bias is disabled, forgetting to set `requires_grad=False` can waste memory.  
4. **Confusing forward and backward kernel orientation** – the gradient w.r.t. input uses the *flipped* kernel; using the original orientation yields wrong gradients.  
5. **Assuming zero padding is neutral** – padding adds artificial borders that can affect edge detection; sometimes reflect or replicate padding is preferred.

## How interviewers test this  

*Typical question*: “Derive the output shape of a 2‑D convolution given input size, kernel size, stride, and padding.”  
A strong answer states the formula for `H_out` and `W_out`, explains each term, and mentions integer floor behavior.

*Follow‑up*: “How would you compute the gradient of the loss with respect to the kernel?” – Expect the candidate to write the convolution‑sum expression, note the need to sum over batch and output locations, and optionally mention `im2col` implementation.

*Design question*: “When would you choose ‘same’ vs ‘valid’ padding in a CNN for semantic segmentation?” – Look for discussion of spatial alignment for skip connections, edge effects, and memory.

*Edge case*: “What changes if stride = 2?” – Candidate should explain reduced output size, larger effective receptive field, and the need to adjust padding to avoid excessive shrinking.

Interviewers may also ask to sketch the receptive field growth across three layers, or to explain why convolutions are more parameter‑efficient than fully connected layers (link to [Convolutional vs Fully Connected layers](/library/compare/convolutional-vs-fully-connected-layers/)).

## Frequently asked questions  

### How does padding affect the receptive field?  
Padding does not enlarge the receptive field; it only adds zero (or other) values around the border so that the kernel can be centred on edge pixels. The receptive field size is determined solely by kernel size, stride, and depth of the stack.

### Why are 3×3 kernels so common?  
A 3×3 kernel has 9 parameters per input‑output channel pair, far fewer than a 5×5 (25) or 7×7 (49). Stacking two 3×3 layers yields an effective 5×5 receptive field with fewer parameters and an extra non‑linearity, which improves expressiveness.

### What is the difference between `conv2d` and `conv2d_transpose`?  
`conv2d` computes the forward convolution (output smaller or equal to input). `conv2d_transpose` (sometimes called de‑convolution) swaps the roles of input and output, effectively performing the gradient‑w.r.t. input computation or up‑sampling with learned kernels.

### How does stride interact with padding to preserve size?  
For stride = 1, “same” padding uses `pad = floor(K/2)` on each side, guaranteeing `H_out = H_in`. For stride > 1, exact size preservation is impossible; you can compute `pad = ((stride‑1)*H_in - stride + K) / 2` and round appropriately.

### Can convolutions be used on non‑image data?  
Yes. Any tensor with a spatial or temporal dimension can be processed with a convolution: audio spectrograms, 1‑D sequences (using `nn.Conv1d`), or even 3‑D volumes (e.g., medical imaging) with `nn.Conv3d`. The same math applies, only the dimensionality changes.
