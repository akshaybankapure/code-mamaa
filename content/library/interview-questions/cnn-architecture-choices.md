---
title: Convolutional neural network architecture choices
description: Learn interview‑ready concepts on CNN filter size, stride, padding, and depthwise separable convolutions, with questions, model answers and red‑flags.
track: ml-fundamentals
updated: 2026-12-24
review: passed
---
## What interviewers are looking for
- Clear definition of filter size, stride, padding and their effect on output dimensions.  
- Ability to compute output shape using `((W‑F+2P)/S)+1`.  
- Understanding of receptive field growth across layers.  
- Knowledge of when to prefer standard vs depthwise separable convolutions (parameter efficiency vs accuracy).  
- Insight into trade‑offs between computational cost, memory, and representational power.  
- Capability to debug shape mismatches and performance bottlenecks.  

## Interview questions and answers

### 1. What does a convolutional filter (kernel) do, and how does its size affect the learned features?
A filter slides over the input tensor, computing a weighted sum at each location; the weights are learned during training. Small kernels (e.g., 3×3) capture local patterns such as edges and are stacked to increase receptive field, while larger kernels (e.g., 7×7) capture broader context in a single layer but use more parameters and may over‑smooth.  
**Follow-up:** How does stacking multiple 3×3 layers compare to a single 7×7 layer in terms of parameters and receptive field?

### 2. Derive the output height/width of a convolution given input size W, filter size F, stride S and padding P.
The output dimension is `⌊(W‑F+2P)/S⌋ + 1`, i.e. floor (integer) division followed by adding one. For example, a 32×32 input, 5×5 filter, stride 2, padding 1 yields `⌊(32‑5+2)/2⌋ + 1 = 15` pixels.  
**Follow-up:** What happens if the division is not integral, and how would you handle it in a framework like PyTorch?

### 3. Explain the difference between “valid” and “same” padding.
“Valid” padding means P = 0, so the filter never exceeds the input border; output shrinks. “Same” padding chooses P so that output size equals input size when S = 1, typically `P = floor(F/2)` for odd‑sized kernels. For even‑sized kernels (e.g., 4×4) you need asymmetric padding, e.g., `padding = (F/2‑1, F/2)` (left/top = 1, right/bottom = 2), to keep the spatial dimensions unchanged. This preserves spatial resolution, useful for fully convolutional networks.  
**Follow-up:** How would you implement “same” padding for an even‑sized kernel such as 4×4?

### 4. How does stride influence the receptive field and computational cost?
Increasing stride reduces output resolution, shrinking the number of activations and thus FLOPs, but also enlarges the effective receptive field per output because each step skips more input pixels. A stride of 2 halves height and width, cutting computation by ~75 % while roughly doubling the receptive‑field step size.  
**Follow-up:** When might you deliberately use a stride > 1 instead of a pooling layer?

### 5. What is a depthwise separable convolution and why is it useful?
A depthwise separable convolution splits a standard convolution into (1) a depthwise step that applies a single spatial filter per input channel, and (2) a pointwise 1×1 convolution that mixes channels. This reduces parameters from `K·K·C_in·C_out` to `K·K·C_in + C_in·C_out`, often cutting FLOPs by > 70 % with modest accuracy loss, making it attractive for mobile or real‑time models.  
**Follow-up:** In what scenarios might a depthwise separable layer hurt performance compared to a regular convolution?

### 6. Compute the parameter count for a 3×3 convolution with 64 input and 128 output channels, then for its depthwise separable equivalent.
Standard: `3*3*64*128 = 221,184` parameters. Depthwise: `3*3*64 = 576` (depthwise) + `1*1*64*128 = 8,192` (pointwise) = **8,768** parameters. The separable version uses ~96 % fewer parameters.  
**Follow-up:** How does this reduction translate to memory bandwidth on typical GPUs?

### 7. You observe a shape mismatch error after adding a new convolutional block. What systematic steps do you take to debug it?
First, write down the expected output shape using the formula from Q2 for each layer. Then, print tensor shapes after each operation (e.g., `print(x.shape)`). Verify padding and stride values, especially when mixing “valid” and “same”. Check that batch‑norm or activation layers do not alter dimensions unexpectedly. Finally, confirm that the final flatten or global‑pool matches the classifier input.  
**Follow-up:** How would you adjust the architecture if the mismatch occurs only for odd‑sized inputs?

### 8. Compare the impact of using a 5×5 kernel with stride 1 vs. two consecutive 3×3 kernels with stride 1 on receptive field and parameter efficiency.
Two 3×3 layers have an effective receptive field of 5×5 (since each adds 2 pixels), but they use `2*(3*3*C_in*C_mid)` parameters versus a single 5×5 layer’s `5*5*C_in*C_out`. Assuming equal channel sizes, the stacked approach uses roughly `2/(5/3)² ≈ 0.72` of the parameters and adds an extra non‑linearity, often improving expressiveness.  
**Follow-up:** How does this reasoning change if you also insert a stride 2 between the two 3×3 layers?

### 9. When designing a CNN for a resource‑constrained edge device, which architectural knobs would you tune and why?
Prioritise depthwise separable or grouped convolutions to cut parameters and FLOPs, use smaller kernels (3×3) stacked shallowly, reduce channel width, and replace max‑pooling with stride 2 convolutions to avoid extra memory copies. Also consider quantisation and early exit branches. These choices directly lower latency and power while preserving most accuracy.  
**Follow-up:** How would you evaluate the trade‑off between accuracy loss and latency gain quantitatively?

### 10. Explain how the choice of padding interacts with the bias‑variance trade‑off.
“Same” padding retains spatial resolution, allowing deeper networks that can fit complex functions, potentially increasing variance if data are limited. “Valid” padding reduces feature‑map size, acting as an implicit regulariser by discarding border information, which can lower variance but increase bias. The balance depends on dataset size and task complexity; see [bias-variance trade‑off explained](/library/concepts/bias-variance-tradeoff/).  
**Follow-up:** Which regularisation technique could you combine with aggressive padding to control variance?

### 11. Design a CNN block that balances parameter efficiency and expressive power for a 224×224 image classification task.
Use a 3×3 depthwise convolution (stride 1, padding 1) followed by batch‑norm and ReLU, then a 1×1 pointwise convolution expanding channels by a factor of 4, another batch‑norm and ReLU, and finally a stride 2 1×1 convolution to down‑sample. This mirrors the MobileNetV2 inverted residual block, offering low parameters while preserving a wide receptive field through depthwise stacking.  
**Follow-up:** How would you modify the block if you needed to preserve more spatial detail for segmentation?

### 12. How does dilated (atrous) convolution differ from increasing kernel size, and when would you choose it?
Dilated convolution inserts zeros between kernel elements, effectively enlarging the receptive field without adding parameters or reducing resolution. It is useful for dense prediction tasks (e.g., segmentation) where you need a large context but cannot afford pooling. Unlike a larger kernel, dilation maintains the same number of weights, keeping compute constant.  
**Follow-up:** What is a potential downside of high dilation rates on feature smoothness?

### 13. Senior‑level: Propose a strategy to automatically search for optimal filter sizes and depthwise separable placements in a given backbone.
Employ neural architecture search (NAS) with a search space that toggles each convolution between standard and depthwise separable, and samples kernel sizes {3,5,7}. Use a differentiable proxy (e.g., DARTS) to evaluate latency‑aware loss: `L = CE + λ * latency`. The controller learns to allocate larger kernels where receptive field matters (early layers) and depthwise separable ops where channel mixing dominates (later layers).  
**Follow-up:** How would you validate that the discovered architecture generalises beyond the validation set used during search?

## Red flags in answers
- Claiming “larger kernels are always better” without discussing parameter cost or over‑smoothing.  
- Ignoring the output‑shape formula or providing an incorrect expression.  
- Saying depthwise separable convolutions always improve accuracy; they mainly reduce computation.  
- Failing to mention padding’s effect on border information or assuming “same” padding is free.  
- Providing vague debugging steps like “just check the code” instead of systematic shape tracing.  
- Overlooking the interaction with the bias‑variance trade‑off or regularisation.  
- Suggesting pooling as the only way to down‑sample, ignoring stride‑2 convolutions.  
- Not differentiating between dilation and larger kernels when asked about receptive field.
