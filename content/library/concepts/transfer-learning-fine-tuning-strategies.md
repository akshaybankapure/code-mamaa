---
title: Transfer learning and fine‑tuning strategies
description: Learn how transfer learning and fine‑tuning adapt pre‑trained models, the mechanics of freezing layers, learning‑rate schedules, and domain‑adaptation...
track: ml-fundamentals
updated: 2026-12-10
review: passed
---
## Intuition

A deep network learns a hierarchy of features: early layers capture generic patterns (edges, textures), while deeper layers become task‑specific. If the new problem shares low‑level structure with the source problem, we can keep the generic layers unchanged and only adjust the higher layers. Freezing the stable part of the network prevents over‑fitting on the small target set and preserves the knowledge encoded in the weights. Fine‑tuning then refines the remaining parameters, often with a smaller learning rate, to specialise the model for the new domain.

## How it works

1. **Select a pre‑trained backbone**  
   Choose a model whose architecture matches the input modality (e.g., ResNet‑50 for images, BERT for text). The backbone provides a mapping `f_θ(x)` where `θ` are the learned weights.

2. **Replace the head**  
   Remove the original classification head and attach a new head `g_φ(.)` appropriate for the target task (e.g., a linear layer for binary classification). The combined model is `ŷ = g_φ(f_θ(x))`.

3. **Freeze layers**  
   For a set `L_frozen ⊂ L` of layers, set `requires_grad = False`. The loss gradient does not flow into those parameters, so they stay at their source values.

4. **Choose learning‑rate schedule**  
   - **Base LR** `η_base` for unfrozen layers (often 1e‑3 to 1e‑4).  
   - **Reduced LR** `η_frozen = η_base * λ` for layers that are *not* frozen but we want to adapt slowly (λ ≈ 0.1).  
   - Optionally use a schedule such as cosine decay or step decay.

5. **Define loss**  
   For classification use cross‑entropy: `L = - Σ_i y_i log softmax(z_i)`. For regression use MSE. The loss is computed on the target dataset only.

6. **Optimization**  
   Apply a gradient‑descent variant (e.g., Adam) to update the unfrozen parameters:  
   `θ_new = θ - η * ∇_θ L` for each trainable layer.  

7. **Domain adaptation (optional)**  
   - **Feature‑alignment**: add a domain classifier and use a gradient reversal layer to encourage domain‑invariant features.  
   - **Adversarial fine‑tuning**: minimise source task loss while maximising domain confusion.  
   - **Self‑training**: generate pseudo‑labels on unlabeled target data and continue training.

The key formula for a two‑stage schedule is:

```
η_l = η_base            if layer l ∈ L_trainable
η_l = η_base * λ        if layer l ∈ L_slow
η_l = 0                 if layer l ∈ L_frozen
```

where `λ` is a small factor (0.01–0.1).

## Worked example

Suppose we have 5 000 labelled images of a specific medical condition and want to use ImageNet‑pre‑trained ResNet‑50.

```python
import torch, torchvision
from torch import nn, optim

# 1. Load backbone
backbone = torchvision.models.resnet50(
    weights=torchvision.models.ResNet50_Weights.DEFAULT
)

# 2. Freeze early blocks
for name, param in backbone.named_parameters():
    if any(block in name for block in ["layer1", "layer2"]):
        param.requires_grad = False   # L_frozen

# 3. Replace head
num_classes = 2
backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)  # new head g_φ

# 4. Optimiser with layer‑wise LR
optimizer = optim.Adam([
    {"params": backbone.fc.parameters(), "lr": 1e-3},
    {"params": [p for n, p in backbone.named_parameters()
                if p.requires_grad and "layer3" in n], "lr": 1e-4},
    {"params": [p for n, p in backbone.named_parameters()
                if p.requires_grad and "layer4" in n], "lr": 1e-5},
])

criterion = nn.CrossEntropyLoss()

# 5. Simple training loop
for epoch in range(10):
    for xb, yb in train_loader:          # small target dataloader
        optimizer.zero_grad()
        logits = backbone(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
```

In this script the first two residual blocks are frozen, `layer3` learns with a reduced LR, and the new head learns fastest. After a few epochs the model typically reaches >80 % accuracy on the validation set, far higher than a randomly initialised network trained on the same 5 000 images.

## When to use it and trade‑offs

| Situation                               | Recommended strategy                               | Trade‑off |
|----------------------------------------|----------------------------------------------------|-----------|
| Large source, tiny target (≤ 1 % of source size) | Freeze most layers, fine‑tune only head or last block | Low risk of over‑fit, may miss domain‑specific low‑level cues |
| Moderate target (5–10 % of source)    | Freeze early layers, fine‑tune middle + head with layer‑wise LR | Better adaptation, higher compute |
| Target domain differs in style (e.g., medical imaging vs natural images) | Add domain‑alignment loss or self‑training | Extra complexity, needs unlabeled target data |
| Real‑time inference constraint         | Freeze all but head, use lightweight head (e.g., linear or 1‑x‑1 conv) | Fast inference, possibly lower accuracy |
| Multi‑task or continual learning        | Keep most layers trainable with small LR, use regularisation (e.g., Elastic Weight Consolidation) | Balances plasticity and stability, higher memory |

## Common mistakes

* **Freezing too many layers** – early layers may still need adaptation to colour or sensor differences; performance plateaus.
* **Using the same learning rate for all trainable layers** – deep layers often require a smaller step to avoid destroying useful representations.
* **Neglecting batch‑norm statistics** – when freezing a layer, also set it to evaluation mode or recompute running means on the target data.
* **Over‑fitting the head** – with very few samples, a high‑capacity head (e.g., several dense layers) memorises noise; prefer a linear head or add dropout.
* **Mismatched input preprocessing** – the source model expects a specific normalisation (mean/std); applying a different scaling breaks the learned filters.
* **Ignoring domain shift** – assuming the source and target distributions are identical leads to poor calibration; consider domain‑adaptation techniques.

## How interviewers test this

* **Typical question**: “Explain the steps you would fine‑tune a BERT model for sentiment analysis with only 1 000 labelled reviews.”  
  *Strong answer*: mention loading a pre‑trained checkpoint, adding a classification head, freezing lower transformer layers, using a smaller learning rate for the unfrozen layers, possibly employing a learning‑rate scheduler, and validating with cross‑validation. Reference the bias‑variance trade‑off (link) to justify freezing.

* **Follow‑up**: “What if the target domain uses a different vocabulary?” – discuss extending the tokenizer, using domain‑adaptive pre‑training (masked‑LM on target corpus), or adding an embedding‑layer fine‑tune.

* **Scenario**: “Your validation loss diverges after a few epochs of fine‑tuning.” – answer should cover learning‑rate too high, frozen batch‑norm, and the need for gradient‑clipping or a different optimiser (link to gradient‑descent variants).

* **Design question**: “Compare fine‑tuning a CNN versus training from scratch on a small dataset.” – discuss data efficiency, risk of over‑fitting, and computational cost, linking to the bias‑variance trade‑off.

## Frequently asked questions

### How many layers should I freeze?

It depends on target data size and similarity to the source. A common heuristic is to freeze all layers up to the block where receptive fields roughly match the target resolution; for very small datasets, freeze everything except the final classification head.

### Should I always use a smaller learning rate for fine‑tuning?

Yes, because the pre‑trained weights are already near a good optimum. A learning rate an order of magnitude lower than the one used for training from scratch prevents catastrophic forgetting while still allowing adaptation.

### What is the role of batch‑normalisation during fine‑tuning?

If a layer is frozen, set it to evaluation mode so its running mean/variance are not updated. If the target data distribution differs, you may recompute these statistics on the target set while keeping the weights frozen.

### When is domain‑adaptive pre‑training preferable to simple fine‑tuning?

When the source and target domains differ substantially (e.g., medical X‑rays vs natural images). Pre‑training on unlabeled target data with the same self‑supervised objective aligns feature spaces before the supervised fine‑tuning step.

### Can I fine‑tune a model with a different input size than the source model?

Most convolutional backbones accept variable spatial sizes, but fully‑connected heads often require a fixed size. Replace the head with a global‑average‑pooling followed by a linear layer to handle arbitrary dimensions.  

---  

*Related concepts*: [bias-variance trade-off explained](/library/concepts/bias-variance-tradeoff/), [gradient descent variants and convergence](/library/concepts/gradient-descent-variants-convergence/), [regularisation techniques beyond L1/L2](/library/concepts/regularisation-techniques-beyond-l1-l2/).
