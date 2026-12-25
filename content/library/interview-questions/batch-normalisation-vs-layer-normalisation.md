---
title: Batch Normalisation vs Layer Normalisation
description: Learn how to explain, compare, and apply batch‑norm and layer‑norm in interviews, with model answers, follow‑ups, and red‑flags for senior DL roles.
track: deep-learning
updated: 2026-12-25
review: passed
---
## What interviewers are looking for  

- Clear definition of the normalisation computation and the statistics it uses.  
- Understanding of why each method stabilises training and its effect on optimisation dynamics.  
- Ability to choose the appropriate normalisation for a given architecture (CNN, RNN, Transformer, small‑batch regime).  
- Insight into interaction with other tricks such as dropout, weight decay, or learning‑rate schedules.  
- Experience debugging failures that stem from mis‑applied normalisation (e.g., training divergence, poor generalisation).  

## Interview questions and answers  

### 1. What is batch normalisation and how is it computed?  
Batch normalisation normalises each activation channel using the mean µ_B and variance σ²_B computed over the current mini‑batch, then applies a learnable scale γ and shift β: `x̂ = (x‑µ_B)/sqrt(σ²_B+ε); y = γ·x̂ + β`. It reduces internal covariate shift and allows higher learning rates.  
**Follow-up:** How does the behaviour change during inference?  

### 2. Explain layer normalisation and contrast it with batch normalisation.  
Layer normalisation computes µ_L and σ²_L across the features of a single sample (all channels) rather than across the batch. The formula is identical but the statistics are per‑example, making it independent of batch size and suitable for RNNs and Transformers. Unlike batch‑norm, it does not benefit from the regularising effect of batch statistics.  
**Follow-up:** Why is layer‑norm often preferred in transformer encoders?  

### 3. In which scenarios would batch normalisation be problematic?  
When batch size is very small (e.g., < 8) the estimated µ_B and σ²_B become noisy, leading to unstable gradients. It also fails for recurrent models where time‑step dimensions vary, and for online inference where batch statistics are unavailable. In such cases, alternatives like layer‑norm, group‑norm, or instance‑norm are preferred.  
**Follow-up:** How can one mitigate small‑batch batch‑norm issues without changing the normalisation type?  

### 4. How does batch normalisation interact with the optimiser’s learning‑rate schedule?  
Because batch‑norm reduces gradient variance, higher learning rates become stable, and the model tolerates aggressive schedules such as cosine annealing. The learning‑rate schedule does **not** affect the updating of BN’s running‑average statistics; they are refreshed each training step independent of learning‑rate changes.  
**Follow-up:** What impact does batch‑norm have on weight decay?  

### 5. Describe the effect of batch‑norm on gradient flow in deep CNNs.  
By keeping activations centred and with unit variance, batch‑norm prevents vanishing/exploding gradients, allowing very deep networks (e.g., > 100 layers) to train **more easily**, though residual connections are still typically required for such extreme depths. BN also yields a better‑conditioned Jacobian for the normalisation layer, which helps stabilise back‑propagation.  
**Follow-up:** How does this compare to the effect of residual connections?  

### 6. Why is layer‑norm more suitable for RNNs than batch‑norm?  
RNNs process one time step at a time; batch‑norm would require aggregating statistics across time steps and batch, breaking the temporal dependency. Layer‑norm normalises across the hidden dimension for each time step, preserving sequence order and enabling consistent statistics during both training and inference.  
**Follow-up:** Can you combine layer‑norm with recurrent dropout?  

### 7. A CNN model with batch‑norm stops improving after a few epochs. What debugging steps would you take?  
First, verify that the running‑average statistics are being updated (check `model.train()` vs `model.eval()`). Next, inspect the distribution of activations before and after the BN layer to ensure variance ≈ 1. Then, confirm that the learning rate is not too high—batch‑norm can mask divergence early but cause later collapse. Finally, try freezing γ,β or using a smaller ε to see if numerical stability is the issue.  
**Follow-up:** How would you test whether the problem is caused by batch‑norm or by the optimiser’s hyper‑parameters?  

### 8. How does layer‑norm affect the model’s ability to generalise compared to batch‑norm?  
Layer‑norm does not introduce batch‑level stochasticity, so it provides less implicit regularisation. Consequently, models may require stronger explicit regularisers (e.g., dropout or weight decay). Empirically, batch‑norm often yields higher test accuracy on image tasks, while layer‑norm matches or exceeds performance on language models where batch size is constrained.  
**Follow-up:** What regularisation techniques would you pair with layer‑norm in a transformer?  

### 9. Explain the concept of “batch‑norm folding” for inference optimisation.  
During inference, the normalisation can be merged into the preceding linear layer by pre‑computing `W′ = γ·W / sqrt(σ²_B+ε)` and `b′ = γ·(b‑µ_B)/sqrt(σ²_B+ε) + β`. This eliminates the extra BN operation, reduces latency, and is compatible with static graph exporters.  
**Follow-up:** Does folding affect quantisation accuracy?  

### 10. Compare the computational cost of batch‑norm vs layer‑norm on GPU.  
Both require mean and variance reductions, but batch‑norm reduces across the batch dimension, enabling highly parallel reduction kernels; layer‑norm reduces across the feature dimension, which can be less efficient for large channel counts. In practice, batch‑norm is slightly faster on typical CNN shapes, while layer‑norm’s cost is negligible for transformer token sizes (< 512).  
**Follow-up:** How would you profile the overhead in a PyTorch training loop?  

### 11. Design a normalisation strategy for a hybrid CNN‑Transformer model used for video classification.  
Use batch‑norm after each convolutional block to exploit its regularisation on image‑like data where batch sizes are moderate (e.g., 32). For the transformer encoder that processes per‑frame token sequences, apply layer‑norm before the self‑attention and feed‑forward sub‑layers (pre‑norm) to maintain stability with variable sequence lengths. Optionally add group‑norm in later CNN stages if batch size drops due to memory constraints.  
**Follow-up:** How would you handle the transition between BN and LN when concatenating features?  

### 12. What are the main variants of batch‑norm and when would you choose one?  
Variants include Batch‑norm with virtual batches, Sync‑batch‑norm (synchronises statistics across GPUs), and Batch‑renorm (adds a correction term to keep training stable when statistics drift). Sync‑batch‑norm is useful for multi‑GPU training with small per‑GPU batches; Batch‑renorm helps when the moving average lags behind fast‑changing distributions.  
**Follow-up:** Can you implement Sync‑batch‑norm in PyTorch with `torch.nn.SyncBatchNorm`?  

### 13. How does normalisation interact with mixed‑precision training?  
Batch‑norm’s variance computation can suffer from reduced mantissa precision; using FP16 may introduce overflow/underflow. The common practice is to keep BN statistics in FP32 (use `torch.cuda.amp.autocast` with `torch.nn.BatchNorm2d` defaulting to FP32) and cast the output back to FP16. Layer‑norm is less sensitive because it operates on fewer elements per reduction.  
**Follow-up:** What changes, if any, are needed in the optimizer when using mixed precision?  

### 14. Explain why layer‑norm is often paired with residual connections in deep transformers.  
Layer‑norm stabilises the scale of the summed residual and sub‑layer output, preventing the residual path from dominating. Pre‑norm (LN before the sub‑layer) further ensures that the gradient can flow through many layers without vanishing, a property demonstrated empirically in very deep transformers (> 48 layers).  
**Follow-up:** How would you modify the architecture if you wanted to replace LN with RMSNorm?  

### 15. Discuss the trade‑offs of removing normalisation entirely and relying on careful weight initialisation.  
With well‑chosen initialisers (e.g., Kaiming for ReLU), early training can be stable, but as the network deepens the activation distribution still shifts, leading to slower convergence and higher sensitivity to learning‑rate choice. Removing normalisation also eliminates the regularising noise from batch statistics, potentially reducing generalisation. In practice, a small amount of normalisation is preferred unless memory or latency constraints are critical.  
**Follow‑up:** What alternative techniques can mitigate internal covariate shift without explicit normalisation?  

## Red flags in answers  

- Claiming batch‑norm “always improves accuracy” without mentioning batch‑size dependence.  
- Stating that layer‑norm “normalises across the batch” – conflates the two methods.  
- Ignoring the need to switch to evaluation mode for inference; suggests using training statistics at test time.  
- Suggesting that normalisation eliminates the need for any other regularisation.  
- Providing vague debugging steps such as “just increase the learning rate” without linking to gradient stability or statistic noise.  
- Overlooking the interaction with mixed‑precision or multi‑GPU training, which are common in production settings.
