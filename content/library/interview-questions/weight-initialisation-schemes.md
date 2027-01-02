---
title: Weight Initialization Schemes
description: Learn interview‑ready explanations of Xavier, He, and orthogonal weight initialization, their theory, practical effects, and how senior candidates answer...
track: deep-learning
updated: 2026-12-25
review: flagged
---
Weight initialization is a staple topic for deep‑learning roles ranging from junior ML engineers to senior AI architects. Interviewers probe both the mathematical reasoning behind schemes and the hands‑on impact on convergence, especially when combined with batch‑norm, residual blocks, or large‑scale vision models. Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls in candidate responses.  

## What interviewers are looking for  

- Clear statement of the variance‑preserving principle behind Xavier and He initialisation.  
- Ability to derive the appropriate scale for a given activation (linear/tanh vs ReLU).  
- Understanding of orthogonal initialisation’s effect on signal propagation and why it matters for deep linear or recurrent nets.  
- Awareness of how these schemes interact with batch normalisation, residual connections, and optimiser hyper‑parameters.  
- Practical debugging experience: recognising symptoms of bad init and choosing a fix.  
- Design intuition for custom initialisers in novel architectures (e.g., depth‑wise convolutions, transformer feed‑forward layers).  

## Interview questions and answers  

### 1. What problem does weight initialization aim to solve in deep networks?  

A good initialisation prevents activations and gradients from vanishing or exploding as they pass through many layers. If the variance of the forward signal shrinks, later layers receive near‑zero inputs and learning stalls; if it grows, gradients become unstable and optimisation diverges. Proper scaling keeps the signal’s variance roughly constant across layers, enabling stable training from the first step.  

**Follow‑up:** How does the choice of activation function influence the appropriate scaling factor?  

### 2. State the Xavier (Glorot) initialisation formula for a fully‑connected layer and explain its derivation.  

For a layer with `n_in` inputs and `n_out` outputs, Xavier draws weights from a distribution with zero mean and variance `2 / (n_in + n_out)`. The derivation assumes that both forward activations and backward gradients have the same expected variance, leading to the symmetric average of fan‑in and fan‑out. In practice we use `uniform(-sqrt(6/(n_in+n_out)), sqrt(6/(n_in+n_out)))` or a normal with that variance.  

**Follow‑up:** Why might Xavier be insufficient for ReLU activations?  

### 3. How does He (Kaiming) initialisation modify the Xavier scheme, and why is it better for ReLU?  

He initialisation sets the variance to `2 / n_in` (or `2 / fan_in`) because ReLU zeroes out roughly half the inputs, reducing the effective signal variance by a factor of 0.5. Scaling by 2 compensates for this loss, preserving variance through the non‑linearities. The common implementation draws from `normal(0, sqrt(2/n_in))` or `uniform(-sqrt(6/n_in), sqrt(6/n_in))`.  

**Follow‑post:** How would you adapt He for a leaky ReLU with negative slope α?  

### 4. Explain orthogonal weight initialization and its theoretical advantage for deep linear or recurrent networks.  

Orthogonal initialisation constructs weight matrices `W` such that `WᵀW = I`. This preserves the L2 norm of any input vector, ensuring that the singular values are all 1. Consequently, both forward activations and backward gradients retain their magnitude regardless of depth, eliminating systematic scaling drift. The benefit is most pronounced in very deep linear stacks or RNNs where repeated matrix multiplications otherwise amplify or diminish signals.  

**Follow‑up:** What practical method can generate an orthogonal matrix for a convolutional kernel?  

### 5. When would you prefer orthogonal initialisation over He for a convolutional layer?  

If the network contains many sequential linear transformations without intervening normalisation—e.g., a deep residual block without batch norm—or if the model is an RNN or a transformer where the feed‑forward layers are essentially linear, orthogonal init can improve gradient flow. In contrast, for standard CNNs with ReLU and batch norm, He is usually sufficient and cheaper to compute.  

**Follow‑up:** How does batch normalisation affect the importance of the initialisation scheme?  

### 6. A 50‑layer CNN with ReLU activations fails to converge; loss stays flat. What diagnostic steps would you take, and how could weight initialization be the culprit?  

First, inspect the distribution of activations after a few layers; if they are all near zero, the network may be stuck in a dead‑ReLU regime caused by too small initial weights. Next, check gradient norms; vanishing gradients indicate poor variance propagation. If both symptoms appear, re‑initialise using He normal with a slightly larger gain (e.g., `sqrt(2) * 1.1`) or switch to orthogonal init for the first convolution. Adding a small bias (e.g., 0.1) to the first ReLU layer can also break symmetry.  

**Follow‑up:** How would you verify that the problem was indeed the initialisation after making the change?  

### 7. Describe how you would implement a custom initializer for a transformer’s feed‑forward sub‑layer that uses GELU activation.  

GELU behaves like a scaled version of ReLU with a non‑zero mean; a practical approach is to use He‑like scaling but with a gain factor reflecting the activation’s variance (≈1.15 for GELU). In code:  

```python
import torch, math
def gelu_he_init(tensor):
    fan_in = tensor.size(-2)  # input dimension
    gain = 1.15
    std = gain * math.sqrt(2.0 / fan_in)
    with torch.no_grad():
        return tensor.normal_(0, std)
```  

This respects the variance‑preserving principle while accounting for GELU’s smoother shape.  

**Follow‑up:** If the transformer also employs layer scaling, how does that interact with the initializer?  

### 8. How does weight decay interact with different initialisation schemes, and what should you watch for when using Adam?  

Weight decay adds an L2 penalty that effectively pulls weights toward zero during optimisation. With variance‑preserving initialisation, the early training dynamics rely on the initial scale; excessive decay can shrink weights faster than the optimiser can adapt, leading to under‑activation. When using Adam, which already adapts per‑parameter learning rates, it is common to use the “AdamW” variant where decay is applied after the update, preserving the intended variance of the initialisation longer.  

**Follow‑up:** What symptom would indicate that weight decay is too strong for a given init?  

### 9. Compare the effect of Xavier initialisation on a network with sigmoid activations versus one with tanh.  

Both sigmoid and tanh saturate for large magnitude inputs, but tanh is zero‑centered, reducing bias in gradient flow. Xavier’s symmetric variance (`2/(n_in+n_out)`) is derived assuming linear or zero‑centered activations; for sigmoid, the non‑zero mean can still cause a small bias, so practitioners often scale down the variance (e.g., `1/(n_in)`) or use a smaller gain. Empirically, tanh networks benefit more directly from Xavier, while sigmoid networks may need a reduced gain or a different scheme such as LeCun normal (`1/n_in`).  

**Follow‑up:** How would you adjust the learning rate if you kept Xavier with sigmoid activations?  

### 10. In a deep residual network, you observe exploding gradients despite using He initialisation. What could be causing this, and how would you fix it?  

Exploding gradients can arise from residual branches that add unscaled outputs, effectively multiplying variance by the depth. Even with He init, the additive identity can cause variance to grow linearly with the number of blocks. Remedies include: inserting a scaling factor (e.g., `1/√2`) on each residual branch, applying batch normalisation after the addition, or using stochastic depth to reduce effective depth during early training.  

**Follow‑up:** How does layer scaling, as described in the “layer scaling and residual scaling” cheat sheet, address this issue?  

### 11. Design an experiment to compare orthogonal, He, and Xavier initialisation on a small CNN trained on CIFAR‑10. Outline metrics and expected outcomes.  

Train three identical CNNs differing only in weight init. Use the same random seed, optimiser (Adam with default β), and learning‑rate schedule. Record: (1) training loss curve for the first 5 epochs, (2) gradient norm distribution per layer after epoch 1, (3) final test accuracy after 50 epochs. Expect He to converge fastest for ReLU‑based CNN, orthogonal to show similar early stability but slightly slower due to lack of ReLU‑specific gain, and Xavier to lag behind with higher early loss. Plotting gradient norms will reveal that orthogonal maintains a tighter distribution across depth.  

**Follow‑up:** If the orthogonal model underperforms, what hyper‑parameter would you tweak first?  

### 12. Explain why initializing biases to zero is usually safe, but why a small positive bias is sometimes added to ReLU layers.  

Zero bias preserves symmetry across neurons, allowing the optimiser to break it via weight updates. However, ReLU outputs zero for negative pre‑activations; with zero bias, many units may start dead if the initial weighted sum is negative. Adding a small positive bias (e.g., 0.1) shifts the pre‑activation distribution rightward, ensuring a fraction of units fire at the start, which can speed up early learning.  

**Follow‑up:** How does this practice interact with batch normalisation?  

### 13. How would you modify the initialisation strategy for a depth‑wise separable convolution in a MobileNet‑style architecture?  

Depth‑wise kernels have very few parameters per channel, so variance estimates become noisy. A common practice is to initialise each depth‑wise filter with He normal using `fan_in = kernel_size * kernel_size`, ignoring the channel count, and initialise the pointwise (1×1) expansion layer with standard He based on its fan‑in. This preserves variance within each channel while allowing the pointwise projection to mix information effectively.  

**Follow‑up:** Would you consider orthogonal init for the pointwise layer, and why?  

### 14. A model trained with He init shows slower convergence when you switch from SGD to Adam. What could explain this behaviour?  

Adam adapts learning rates per parameter based on first and second moments; the effective step size can become smaller for parameters with large initial variance. He init gives relatively large weight magnitudes, causing Adam’s adaptive denominator to grow quickly and damp updates. Reducing the He gain (e.g., multiply by 0.8) or lowering Adam’s `eps` can restore a comparable effective step size.  

**Follow‑up:** How would you verify that the slower convergence is due to the adaptive scaling rather than a bug?  

### 15. Discuss the role of weight initialization when training very large transformer models with mixed‑precision.  

In mixed‑precision training, the dynamic range of FP16 is limited; large initial weight magnitudes can cause overflow or underflow after scaling. Using a variance‑preserving init (He for GELU, orthogonal for linear projections) with a modest gain keeps activations within the FP16 range. Additionally, transformers often employ layer‑norm before the feed‑forward, which further stabilises the scale, making the exact init less critical but still important for early training stability.  

**Follow‑up:** Which other technique from the list (e.g., learning‑rate schedulers) helps mitigate init‑related instability in large transformers?  

## Red flags in answers  

- Claiming “Xavier always works best” without qualification; ignores activation‑specific scaling.  
- Stating that orthogonal init is universally superior; neglects computational cost and limited benefit when batch norm is present.  
- Confusing fan‑in with fan‑out or using the wrong denominator in the variance formula.  
- Mentioning only “random normal” as a catch‑all and not linking the distribution to variance preservation.  
- Ignoring the interaction with optimiser hyper‑parameters (e.g., Adam’s `eps`) or regularisation (weight decay).  
- Providing vague debugging steps like “just increase learning rate” without checking activation/gradient statistics.  
- Overlooking bias initialisation considerations for ReLU networks.  
- Suggesting to initialise all layers with the same scheme regardless of layer type (e.g., using He for embedding layers that are linear).
