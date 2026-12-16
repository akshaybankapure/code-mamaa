---
title: Prompt‑tuning versus fine‑tuning trade‑offs
description: Learn the trade‑offs between full fine‑tuning and lightweight prompt‑tuning for LLMs, covering cost, data needs, and generalisation.
track: llm-genai
updated: 2026-12-15
review: passed
---
What it is: full fine‑tuning updates every weight of a large language model, while prompt‑tuning (including prefix‑tuning and in‑context prompting) keeps the base model frozen and learns only a small set of additional parameters or leverages clever prompts. **Adapter‑based PEFT** is a related family of techniques that also freezes the base model but inserts small trainable modules; it is not a form of prompt‑tuning. Why it matters: the choice determines compute budget, data collection effort, deployment latency, and how well the model retains its original capabilities.  

## Intuition  

Fine‑tuning is like retraining a car’s engine after a major modification: you replace or adjust many components to optimise for a new task. Prompt‑tuning is more like adding a specialised GPS overlay that guides the existing engine without touching its internals. Because the base model’s parameters stay unchanged, prompt methods are cheap to train, require far fewer labelled examples, and preserve the model’s broad knowledge. However, they inherit the base model’s biases and may struggle on tasks that need substantial representational change.  

## How it works  

1. **Full fine‑tuning**  
   *Objective*: minimise task loss `L(θ) = Σ_i ℓ(f(x_i;θ), y_i)` over the entire parameter set `θ`.  
   *Procedure*:  
   - Initialise `θ` with the pre‑trained checkpoint.  
   - Run back‑propagation on the task dataset, updating all layers with an optimizer (e.g., AdamW).  
   - Optionally use learning‑rate schedules, gradient checkpointing, or mixed‑precision to fit large models in memory.  

2. **Prompt‑tuning variants**  
   *a. Prefix‑tuning / soft prompts*  
   - Introduce a learnable tensor `P ∈ ℝ^{L_p × d}` where `L_p` is the number of virtual tokens and `d` the model dimension.  
   - Concatenate `P` to the real token embeddings before the first transformer block.  
   - Optimise only `P` with the same loss `L(P)`, keeping `θ` frozen.  

   *b. Adapter‑based PEFT* (parameter‑efficient fine‑tuning)  
   - Insert small bottleneck modules `A(x) = W_{up}·σ(W_{down}·x)` after each transformer layer, where `W_{down}` reduces dimensionality, `σ` is a non‑linearity (e.g., ReLU), and `W_{up}` restores the original size.  
   - Train only the adapter weights, freeze `θ`.  

   *c. In‑context / few‑shot prompting*  
   - No trainable parameters. Construct a prompt `C = [instruction; examples; query]`.  
   - The model processes `C` as ordinary input; the loss is computed only on the query part.  

Key formula for soft‑prompt inference:  
`h_0 = concat(P, embed(tokens))` → feed `h_0` through frozen transformer layers → output logits.  

The computational cost of a forward pass is unchanged; the extra cost is the storage of `P` (often < 0.1 % of total parameters).  

## Worked example  

Suppose we have a 7 B parameter GPT‑like model and a sentiment classification task with 5 k labelled examples.

```python
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Demo model (GPT‑2 medium ≈ 355 M params)
model = GPT2LMHeadModel.from_pretrained("gpt2-medium")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2-medium")
model.eval()

# Freeze the base model parameters
for p in model.parameters():
    p.requires_grad = False

# ---- Soft‑prompt initialisation (L_p = 10) ----
L_p, d = 10, model.config.n_embd
soft_prompt = torch.nn.Parameter(torch.randn(L_p, d) * 0.02)

# Simple classification head (binary sentiment)
num_classes = 2
classifier = torch.nn.Linear(d, num_classes)

optimizer = torch.optim.Adam([soft_prompt, classifier.parameters()], lr=5e-4)

def forward_batch(texts, labels):
    # Tokenise real inputs
    enc = tokenizer(texts, return_tensors="pt", padding=True)
    input_ids = enc.input_ids  # (B, S)

    # Embed and prepend soft prompt
    embeds = model.transformer.wte(input_ids)          # (B, S, d)
    prompt = soft_prompt.unsqueeze(0).expand(embeds.size(0), -1, -1)  # (B, L_p, d)
    inputs = torch.cat([prompt, embeds], dim=1)        # (B, L_p+S, d)

    # Pass through frozen transformer (use inputs_embeds)
    hidden_states = model.transformer(inputs_embeds=inputs)[0]  # (B, L_p+S, d)

    # Use the representation of the last real token for classification
    last_real_token = hidden_states[:, -1, :]          # (B, d)
    logits = classifier(last_real_token)               # (B, num_classes)

    loss = torch.nn.CrossEntropyLoss()(logits, labels)
    return loss

# Dummy data for illustration
sample_texts = ["I love this product!", "Terrible experience."]
sample_labels = torch.tensor([1, 0])  # 1 = positive, 0 = negative

# Training loop (one epoch)
for epoch in range(1):
    loss = forward_batch(sample_texts, sample_labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

*Full fine‑tuning* would replace `soft_prompt` and `classifier` with `model.parameters()` in the optimizer and typically need several epochs over the same data, consuming roughly 10‑20 × more GPU memory and time.  

## When to use it and trade‑offs  

| Aspect                | Full fine‑tuning                              | Prompt‑tuning (soft prompts / adapters)                |
|-----------------------|-----------------------------------------------|--------------------------------------------------------|
| Compute cost          | High: back‑prop through all layers, often requires multi‑GPU | Low: only a few hundred thousand extra params, cheap gradient updates |
| Data requirement      | Hundreds of thousands to millions of examples for stable convergence | Typically a few **thousand** examples; can work with a few hundred in very low‑resource settings |
| Generalisation        | Can specialise heavily; risk of catastrophic forgetting | Retains base model knowledge; limited task‑specific capacity |
| Deployment latency    | Same inference speed, but larger model checkpoint to ship | Same inference speed; smaller additional checkpoint (≤ 10 MB) |
| Flexibility           | Easy to change architecture (e.g., add heads) | Requires careful prompt design; less control over internal representations |
| Risk of over‑fitting  | Higher if data is scarce                       | Lower because only a tiny parameter set is tuned |

Choose prompt‑tuning when you have tight compute budgets, need rapid iteration, or must serve many downstream tasks from a single frozen model. Opt for full fine‑tuning when the target task diverges strongly from the pre‑training distribution (e.g., domain‑specific jargon) and you can afford the training resources.  

## Common mistakes  

1. **Treating prompts as free‑form text only** – forgetting that soft prompts need a compatible token dimension; mismatched `d` leads to shape errors.  
2. **Neglecting the KV cache** – during inference with a frozen model, forgetting to clear or correctly index the cache can cause prompt tokens to be reused incorrectly across queries. See [KV cache in LLM inference explained](/library/concepts/kv-cache/).  
3. **Using too few virtual tokens** – a soft prompt that is too short cannot encode sufficient task information; empirical studies suggest `L_p` ≈ 10–50 for classification tasks.  
4. **Over‑regularising adapters** – applying strong weight decay to adapter layers can erase the learned signal, especially when data is limited.  
5. **Assuming prompt‑tuning eliminates all bias** – the base model’s biases remain; prompt methods do not automatically mitigate them.  

## How interviewers test this  

*Typical question*: “Explain the trade‑offs between full fine‑tuning and prompt‑tuning for a 13 B parameter LLM.”  

A strong answer should:  
- Define both methods succinctly.  
- Compare compute (GPU‑hours, memory), data needs, and parameter count.  
- Discuss impact on model generalisation and risk of forgetting.  
- Mention practical deployment implications (checkpoint size, latency).  
- Reference a concrete technique (e.g., prefix‑tuning) and a scenario where it shines.  

*Follow‑up probes*:  
- “How does the KV cache affect inference cost for prompt‑tuning?” (expect reference to caching only the base model activations.)  
- “What would you do if a downstream task requires new vocabulary?” (suggest tokenisation strategy or embedding extension.)  
- “Can you combine both approaches?” (mention hybrid methods like LoRA adapters plus a few trainable layers.)  

## Frequently asked questions  

### How many parameters does a typical soft prompt contain?  
Usually a few thousand to a few hundred thousand, depending on virtual token length `L_p` and model dimension `d`. For a 7 B model (`d`≈4096) with `L_p`=20, the prompt has 20 × 4096 ≈ 82 k parameters, less than 0.01 % of the full model.  

### Does prompt‑tuning work for generation tasks as well as classification?  
Yes, but the prompt must encode the desired style or format explicitly. In‑context few‑shot examples are often more effective for open‑ended generation, while soft prompts excel when the task can be framed as a conditional language‑modelling problem.  

### When is full fine‑tuning still preferable despite higher cost?  
When the downstream domain introduces terminology, syntax, or factual knowledge absent from pre‑training, and the performance gap cannot be closed by a small prompt. Also when regulatory constraints require a model that does not retain any pre‑training data.  

### How does prompt‑tuning relate to Retrieval‑Augmented Generation (RAG)?  
Both aim to reduce the amount of task‑specific training. RAG injects external documents at inference time, while prompt‑tuning injects learned embeddings. The two can be combined: a soft prompt can steer the model to better utilise retrieved passages. See [RAG vs fine‑tuning](/library/compare/rag-vs-fine-tuning/).  

### Can I fine‑tune only the final linear head and keep the rest frozen?  
That is a minimal form of parameter‑efficient fine‑tuning, but it still requires gradient flow through the entire network during back‑propagation, so compute cost remains high. Prompt‑tuning avoids this by never back‑propagating through the frozen layers.  

---  

By understanding where compute, data, and generalisation intersect, senior engineers can pick the right adaptation strategy for any LLM‑driven product.
