---
title: Parameter‑efficient fine‑tuning techniques
description: Learn the intuition, mechanics, and trade‑offs of LoRA, prefix‑tuning, adapters, and prompt‑tuning, with examples and interview tips for LLM engineers.
track: llm-genai
updated: 2026-12-15
review: passed
---
Parameter‑efficient fine‑tuning modifies a large language model (LLM) without updating all weights, keeping training cost and storage low while still adapting behaviour to a target task. It matters because full fine‑tuning of billions of parameters is often infeasible in production or interview settings where time, GPU memory, and data are limited.  

## Intuition  

Full fine‑tuning treats the pre‑trained model as a blank slate: every weight is adjusted to minimise the task loss. Parameter‑efficient methods instead inject a small, trainable “side‑car” that reshapes the hidden representations.  

* **LoRA** (Low‑Rank Adaptation) adds low‑rank matrices to each linear layer, effectively learning a rank‑r update that can be applied on‑the‑fly.  
* **Prefix‑tuning** prepends learnable vectors to the key/value cache of each transformer block, steering attention without touching the underlying weights.  
* **Adapters** insert tiny bottleneck modules between transformer layers; the original layers stay frozen while adapters learn a residual transformation.  
* **Prompt‑tuning** optimises a set of virtual token embeddings that are concatenated to the real input, letting the model respond to a task‑specific “soft prompt”.  

All four share a common goal: keep the frozen backbone intact, reduce the number of trainable parameters (often <1 % of the full model), and preserve the ability to switch tasks by swapping the side‑car.  

## How it works  

### LoRA  

For a linear layer with weight `W ∈ ℝ^{d_out × d_in}`, LoRA represents the adapted weight as  

`W' = W + ΔW` where `ΔW = A·B`  

* `A ∈ ℝ^{d_out × r}` and `B ∈ ℝ^{r × d_in}` are learnable, `r << min(d_out, d_in)`.  
* During forward pass: `output = (W + α·A·B)·input` (α is a scaling factor).  
* Back‑propagation updates only `A` and `B`; `W` remains frozen.  

### Prefix‑tuning  

Transformer attention computes  

`Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k)·V`  

Prefix‑tuning augments the key and value matrices with learned prefix tokens `P_K, P_V ∈ ℝ^{L_p × d_k}` (where `L_p` is prefix length). For each layer:  

1. Concatenate `P_K` to the original keys `K`, and `P_V` to `V`.  
2. The query `Q` attends to both real tokens and the prefix.  

Only `P_K` and `P_V` are trained; the original `W_q, W_k, W_v` stay frozen.  

### Adapters  

An adapter sits after the feed‑forward sub‑layer:  

`h = FFN(x)`  

`h' = h + Adapter(h)`  

Adapter consists of two linear projections with a non‑linearity:  

`Adapter(h) = W_up·σ(W_down·h)`  

* `W_down ∈ ℝ^{b × d}`, `W_up ∈ ℝ^{d × b}`, bottleneck size `b << d`.  
* The residual connection ensures the original representation can pass unchanged if the adapter learns zero.  

### Prompt‑tuning  

Define a set of virtual token embeddings `S ∈ ℝ^{L_s × d_model}` (soft prompt length `L_s`). Input embedding sequence `E` becomes  

`E' = concat(S, E)`  

The concatenated sequence is fed through the unchanged transformer. Training updates only `S`.  

All methods rely on the same underlying transformer forward pass; they differ in where the trainable parameters are injected and how they interact with the attention or feed‑forward pathways.  

## Worked example  

Below is a minimal LoRA implementation for a single linear layer in PyTorch. The example fine‑tunes a 768‑dimensional hidden layer of a BERT‑base model on a binary classification task, updating only ~0.01 % of parameters.

```python
import torch
import torch.nn as nn
from transformers import BertModel

class LoRALinear(nn.Module):
    def __init__(self, base_linear, r=4, alpha=32):
        super().__init__()
        self.base = base_linear          # frozen weight
        self.r = r
        self.alpha = alpha
        self.A = nn.Parameter(torch.randn(base_linear.out_features, r) * 0.01)
        self.B = nn.Parameter(torch.randn(r, base_linear.in_features) * 0.01)
        self.scaling = alpha / r

    def forward(self, x):
        return self.base(x) + self.scaling * (x @ self.B.t() @ self.A.t())

# Load frozen BERT
bert = BertModel.from_pretrained('bert-base-uncased')
for p in bert.parameters():
    p.requires_grad = False

# Replace one feed‑forward layer with LoRA
target_layer = bert.encoder.layer[11].output.dense
bert.encoder.layer[11].output.dense = LoRALinear(target_layer, r=8, alpha=16)

# Simple classifier on top
classifier = nn.Linear(768, 2)

# Training loop (pseudo)
optimizer = torch.optim.Adam(list(bert.encoder.layer[11].output.dense.parameters()) +
                            list(classifier.parameters()), lr=1e-4)

for batch in dataloader:
    inputs = tokenizer(batch['text'], return_tensors='pt', padding=True)
    outputs = bert(**inputs).pooler_output
    logits = classifier(outputs)
    loss = nn.CrossEntropyLoss()(logits, batch['label'])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

Key points: only `A`, `B`, and the classifier are updated; the rest of the 110 M parameters stay frozen. The trainable parameter count is `2 * r * d ≈ 2 * 8 * 768 ≈ 12k`, roughly 0.01 % of the model.  

## When to use it and trade‑offs  

| Technique      | Typical trainable % | Memory impact | Inference latency | Best for…                                 |
|----------------|----------------------|--------------|-------------------|-------------------------------------------|
| LoRA           | 0.1–0.5 %            | negligible (adds two small matrices) | unchanged (weights are fused at inference) | Tasks needing many domain adaptations; easy merging of multiple LoRA modules |
| Prefix‑tuning  | 0.2–1 % (per layer)  | modest (stores extra KV prefixes) | slight increase (extra KV concat) | Prompt‑style control, retrieval‑augmented generation |
| Adapters       | 0.5–2 %              | small (bottleneck weights) | unchanged (adapter fused) | Scenarios where layer‑wise specialization is useful, e.g., multilingual fine‑tuning |
| Prompt‑tuning  | ≤0.1 %               | negligible   | unchanged (soft prompt cached) | Very low‑resource settings, rapid prototyping, or when only token‑level steering is needed |

Choose LoRA when you need strong performance close to full fine‑tuning but must keep storage low (e.g., serving many customer‑specific models). Prefix‑tuning shines when the downstream task is naturally expressed as a context (e.g., instruction following) and you want to exploit the KV cache during inference. Adapters are a good middle ground for multi‑task or multilingual setups where each task gets its own adapter stack. Prompt‑tuning is fastest to iterate and works well for tasks that can be expressed with a few soft tokens, but it may under‑perform on tasks requiring deeper representation changes.  

## Common mistakes  

1. **Forgetting to freeze the backbone** – updating the full model defeats the purpose and blows up memory.  
2. **Mismatched dimensions** – LoRA rank `r` must be compatible with both input and output sizes; adapters’ bottleneck `b` should be small enough to stay parameter‑efficient but large enough to capture task signals.  
3. **Neglecting scaling factor** – LoRA’s α controls the magnitude of the update; setting α=1 often leads to under‑fitting, while a too‑large α can destabilise training.  
4. **Using too long a soft prompt** – Prompt‑tuning with hundreds of virtual tokens can erode the parameter advantage and increase KV cache pressure.  
5. **Assuming zero impact on inference** – Prefix‑tuning adds extra KV entries, which can slightly increase latency; profiling is required for latency‑critical services.  

## How interviewers test this  

* **Conceptual question**: “Explain why LoRA can achieve comparable performance to full fine‑tuning while training far fewer parameters.”  
  *Strong answer*: describe low‑rank decomposition, frozen backbone, and the ability to merge updates at inference. Mention that the update lives in a subspace that often captures task‑specific directions.  
* **Implementation prompt**: “Write a PyTorch class that adds a LoRA layer to a linear module.”  
  *What to cover*: initialization of `A`, `B`, scaling factor, forward computation, and ensuring `requires_grad=False` for the base weight.  
* **Design scenario**: “You need to support 100 customer‑specific sentiment classifiers on a 7 B‑parameter model with <2 GB GPU memory.”  
  *Good answer*: propose LoRA per customer, store only the low‑rank matrices, merge at inference, and discuss how to batch multiple LoRAs if needed.  
* **Trade‑off comparison**: “When would you prefer prefix‑tuning over adapters?”  
  *Answer*: when the task can be expressed as a context that should influence attention globally, or when you want to reuse the same prefix across many prompts without altering hidden states.  
* **Follow‑up**: “How does prefix‑tuning interact with the KV cache?” – reference the [KV cache in LLM inference explained](/library/concepts/kv-cache/) page and note that prefixes are prepended to cached keys/values each forward step.  

## Frequently asked questions  

### How does LoRA differ from adding a new linear head?  
LoRA modifies every linear layer with a low‑rank update, preserving the internal representations, whereas a new head only changes the final mapping and cannot adapt intermediate features.  

### Can I combine multiple techniques on the same model?  
Yes. For example, you can use adapters in lower layers and LoRA in the final layers, or stack a soft prompt with a prefix. Care must be taken to avoid overlapping parameter updates that could interfere.  

### Does prompt‑tuning work for non‑English languages?  
It does, but tokenisation strategies affect the soft prompt length needed. Languages with larger vocabularies may require slightly longer prompts to achieve the same expressive power.  

### What is the impact on downstream perplexity?  
Parameter‑efficient methods typically reduce perplexity close to full fine‑tuning for the target domain, but the exact gap depends on task similarity. See the [Perplexity](/library/glossary/perplexity/) entry for the metric definition.  

### Are there any security concerns unique to these methods?  
Since the backbone stays unchanged, vulnerabilities in the pre‑trained model persist. However, injecting malicious prefixes or soft prompts can steer generation, linking to [Prompt Injection Attacks and Mitigation](/library/interview-questions/prompt-injection-attacks-mitigation/).  

---  

These notes give a concise yet thorough grounding in LoRA, prefix‑tuning, adapters, and prompt‑tuning, and equip you to answer interview questions with depth and confidence.
