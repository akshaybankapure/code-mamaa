---
title: Residual Connections and Highway Networks
description: Learn interview‑ready explanations of residual connections and highway networks, covering architecture, training benefits, and deep‑model scaling.
track: deep-learning
updated: 2026-12-25
review: flagged
---
Residual connections and highway networks are common topics for senior ML engineer, AI/LLM engineer, and data‑science interviewees. Expect questions ranging from basic intuition to design trade‑offs for very deep models. Use this page to rehearse concise answers, anticipate follow‑ups, and spot red‑flag responses.

## What interviewers are looking for
- Clear definition of residual and highway blocks and how they differ from plain stacked layers.  
- Understanding of the gradient‑flow problem and why identity shortcuts mitigate vanishing/exploding gradients.  
- Ability to relate residuals to other stabilising techniques such as batch normalization, layer scaling, or gradient checkpointing.  
- Practical knowledge of when to add residuals, how to tune the transform (`F(x)`) and the gating (`T(x)`) in highway nets.  
- Insight into computational trade‑offs (memory, FLOPs) and how residuals enable training of 100‑plus layer nets.  

## Interview questions and answers

### 1. What is a residual connection and how is it expressed mathematically?
A residual connection adds the input of a block to its output: `y = F(x) + x`, where `F(x)` is the learned transformation (e.g., two conv‑BN‑ReLU layers). The identity shortcut `x` bypasses `F`, allowing the network to learn a residual mapping `F(x) = H(x) – x` instead of the full mapping `H(x)`. This formulation preserves the dimensionality of `x` and enables direct gradient flow through the addition during back‑propagation.  
**Follow-up:** How does the presence of the addition affect the Jacobian of the layer?

### 2. Why do residual connections help mitigate the vanishing gradient problem?
During back‑propagation the gradient of a residual block is `∂L/∂x = ∂L/∂y * (∂F/∂x + I)`. The identity term `I` guarantees that, even if `∂F/∂x` becomes very small, the gradient retains a component equal to the upstream gradient. Consequently, gradients neither vanish nor explode as depth increases, allowing stable training of networks with >100 layers.  
**Follow-up:** Can you give an example where the residual term might still be insufficient?

### 3. How does a highway network differ from a plain residual block?
A highway network introduces a learned gate `T(x)` that controls how much of the transformed signal `H(x)` versus the input `x` passes through: `y = T(x) ⊙ H(x) + (1 – T(x)) ⊙ x`, where `⊙` denotes element‑wise multiplication. The gate `T(x)` is typically a sigmoid‑activated linear layer. Unlike the fixed identity shortcut in ResNets, highway nets can adaptively route information, which is useful for very deep fully‑connected nets where dimensionality changes are frequent.  
**Follow-up:** What initialization strategy is common for the gate bias and why?

### 4. In practice, when would you choose a highway network over a ResNet block?
Highway nets are advantageous when the model contains many fully‑connected layers, such as in language models or tabular deep nets, where preserving the raw input across many transformations is critical. They also help when the network depth exceeds the point where a simple identity shortcut becomes a bottleneck for representation learning, because the gate can learn to bypass unnecessary layers early in training.  
**Follow-up:** How would you modify a highway block for a convolutional architecture?

### 5. Explain how residual connections interact with batch normalization.
Batch normalization (BN) normalises the output of `F(x)` before the addition: `y = BN(F(x)) + x`. BN reduces internal covariate shift, making the scale of `F(x)` more predictable, which in turn stabilises the magnitude of the residual term. When BN is placed after the addition, the combined signal is normalised, potentially diminishing the identity shortcut’s effect. Therefore, the common practice is to apply BN inside the residual branch, not after the merge.  
**Follow-up:** What impact does removing BN from a deep ResNet have on training dynamics?

### 6. Describe a scenario where residual connections could hurt performance.
If the added shortcut bypasses a transformation that needs to be learned for a specific task (e.g., a low‑level feature extractor for fine‑grained texture), the network may over‑rely on the identity path, leading to under‑fitting. This is more likely when the residual branch is shallow relative to the main branch or when the input and output dimensions differ and a poorly designed projection (e.g., `1×1` conv) introduces artefacts.  
**Follow-up:** How would you detect this issue during training?

### 7. How would you implement a residual block with projection shortcuts in PyTorch?
```python
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        self.proj = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        shortcut = self.proj(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += shortcut
        return self.relu(out)
```
The projection (`1×1` conv) aligns channel and spatial dimensions when they differ.  
**Follow-up:** When would you prefer a simple zero‑padding shortcut over a projection?

### 8. What is layer scaling (or residual scaling) and why might it be used in extremely deep nets?
Layer scaling multiplies the residual branch by a small constant `α` before addition: `y = x + α·F(x)`. Setting `α` to values like `0.1` or `0.01` reduces the magnitude of the learned update, preventing early training instability when depth exceeds several hundred layers. It works together with techniques such as gradient checkpointing and mixed‑precision training to keep the effective learning rate of each block modest. See [layer scaling and residual scaling in deep nets](/library/concepts/layer-scaling-residual-scaling/).  
**Follow-up:** How would you choose the scaling factor `α` in practice?

### 9. How do residual connections affect memory consumption during training, and what technique can mitigate this?
Each residual block stores its input for the backward pass, adding roughly the same memory as a standard layer. In very deep models, this can exceed GPU capacity. Gradient checkpointing trades compute for memory by recomputing intermediate activations during back‑propagation instead of storing them all. The checkpointed version stores only a subset of activations, reducing peak memory while preserving the benefits of residual shortcuts. See [gradient checkpointing for memory‑efficient training](/library/concepts/gradient-checkpointing-memory-efficiency/).  
**Follow-up:** What is the impact of checkpointing on training speed?

### 10. Compare the optimisation dynamics of a plain deep network versus a ResNet when using the Adam optimiser.
With Adam, adaptive learning rates compensate for per‑parameter gradient variance, but a plain deep network still suffers from vanishing gradients, leading to very small updates in early layers. In a ResNet, the identity shortcut ensures that gradients reach shallow layers with magnitude close to the upstream gradient, so Adam’s per‑parameter moments are more informative across depth. Consequently, ResNets converge faster and are less sensitive to Adam’s `β1`, `β2` settings.  
**Follow-up:** How would you adjust Adam’s weight decay when training a 200‑layer ResNet?

### 11. Design a residual architecture for a sequence‑to‑sequence transformer that incorporates highway gating.
Start with the standard transformer encoder block, then replace the feed‑forward sub‑layer with a highway layer: compute `H = FeedForward(x)`, `T = σ(W_T x + b_T)`, and output `y = T ⊙ H + (1 – T) ⊙ x`. Keep the residual addition around the multi‑head attention as usual. Initialise the gate bias `b_T` to a negative value (e.g., `-2`) so the network initially favours the identity path, allowing stable early training. This hybrid design blends the proven transformer residual pattern with adaptive gating for deeper stacks.  
**Follow-up:** What validation metric would you monitor to decide if the gate is learning useful behaviour?

### 12. Explain how you would debug a training run where a ResNet’s validation loss plateaus early.
First, verify that the shortcut dimensions match; mismatched projections often cause silent NaNs. Next, inspect gradient norms per block; a vanishing norm indicates the residual branch is being ignored. Visualise activation distributions to ensure BN statistics are stable. If gradients are uniformly small, consider reducing the residual scaling factor or adding a small learning‑rate warm‑up. Finally, check for over‑regularisation (excessive dropout or weight decay) that may suppress the residual signal.  
**Follow-up:** How would you use early stopping criteria to confirm the issue is not simply under‑training?

### 13. When might you combine residual connections with label smoothing, and why?
Label smoothing softens the target distribution, reducing over‑confidence and improving generalisation. In very deep residual networks, the combination is useful because the smoother loss landscape lessens the risk that the identity shortcuts dominate learning, encouraging the residual branches to model finer class distinctions. Empirically, applying label smoothing (`ε = 0.1`) alongside a deep ResNet often yields higher top‑1 accuracy on ImageNet‑scale tasks. See [label smoothing in classification tasks](/library/concepts/label-smoothing-classification/).  
**Follow-up:** Could label smoothing interfere with the gating mechanism in highway networks?

### 14. How would you adapt residual connections for a model that must run on edge devices with strict latency constraints?
Replace standard `3×3` convolutions in the residual branch with depthwise separable or grouped convolutions to cut FLOPs, while keeping the identity shortcut unchanged. Optionally, use a bottleneck design (`1×1` → `3×3` depthwise → `1×1`) to limit channel expansion. Apply layer scaling with a small `α` to allow aggressive quantisation without destabilising training. After training, prune the residual branches that contribute little (low `|F(x)|` magnitude) and fuse the shortcut with the preceding convolution for inference.  
**Follow-up:** What post‑training quantisation technique would you pair with this design?

### 15. Discuss the relationship between residual connections and knowledge distillation.
In knowledge distillation, a student network learns from a teacher’s softened logits. Residual connections make it easier for a student to approximate a deep teacher because the identity paths preserve low‑level information, while the residual branches can focus on mimicking the teacher’s higher‑order features. When designing the student, retaining residual shortcuts even if the depth is reduced helps maintain representational capacity, leading to lower distillation loss and better final accuracy. See [knowledge distillation loss design](/library/concepts/knowledge-distillation-loss-design/).  
**Follow-up:** How would you modify the distillation temperature if the student uses highway gates?

## Red flags in answers
- Claiming residuals *eliminate* vanishing gradients entirely; they mitigate but do not guarantee perfect gradient flow.  
- Ignoring the need for dimension matching and suggesting shortcuts work for any shape.  
- Stating that batch normalization is unnecessary because residuals already solve training instability; both address different issues.  
- Providing vague “it works better” without citing the identity‑plus‑gradient term or empirical evidence.  
- Suggesting that highway gates are always better than simple residuals; the added parameters can hurt efficiency if not justified.  
- Overlooking memory costs and failing to mention checkpointing or scaling for >100‑layer nets.  
- Mis‑describing the gate bias initialization (e.g., using zero instead of a negative value) which leads to early training instability.
