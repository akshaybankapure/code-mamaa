---
title: Prompt‑to‑prompt transfer learning
description: Learn how prompt‑to‑prompt transfer learning fine‑tunes prompts for new tasks without changing model weights, with code, math, interview relevance, and...
track: llm-genai
updated: 2026-12-11
review: passed
---
Prompt‑to‑prompt transfer learning fine‑tunes a prompt template so that a large language model (LLM) can adapt to a new downstream task without changing the model weights. The process optimises the prompt tokens, often using gradient‑based methods or reinforcement learning, to minimise a task‑specific loss.  

## Explanation  
Prompt‑to‑prompt transfer treats the prompt as a learnable parameter vector `p ∈ ℝ^d`. During training, the LLM processes an input `x` concatenated with the prompt `p`, producing an output `y_pred`. The loss `L(y_pred, y_true)` is back‑propagated only through `p`, keeping the model weights frozen. This is analogous to fine‑tuning but operates in the prompt space, which is typically orders of magnitude smaller than the full model.  

The optimisation objective can be written as  
`p* = argmin_p Σ_i L(f(x_i, p), y_i)`  
where `f` denotes the LLM’s forward pass. Because `p` is small, training is fast and memory‑efficient, and the resulting prompt can be reused across multiple instances of the same task.  

## Example  
Suppose we want an LLM to summarise news articles. We initialise a 10‑token prompt:  
`p = ["Summarise:", "<mask>", "<mask>", "<mask>", "<mask>", "<mask>", "<mask>", "<mask>", "<mask>", "<mask>"]`  
Using a small dataset of 200 article‑summary pairs, we fine‑tune only the embeddings of the `<mask>` tokens. After 5 epochs, the prompt becomes:  
`p = ["Summarise:", "The", "economy", "is", "growing", "rapidly", ".", ".", ".", "."]`  
When fed into the LLM, the model generates concise summaries that match the target format.  

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# GPT‑2 does not have a <mask> token by default; add it as a special token
special_tokens = {"additional_special_tokens": ["<mask>"]}
tokenizer.add_special_tokens(special_tokens)
model.resize_token_embeddings(len(tokenizer))

# Initialise prompt tokens (10 tokens)
prompt_text = ["Summarise:"] + ["<mask>"] * 9
prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids  # shape [1, 10]
prompt_embeds = model.get_input_embeddings()(prompt_ids)  # shape [1, 10, embed_dim]
prompt_embeds.requires_grad_(True)

# Dummy placeholders for article data (replace with real tensors)
article_ids = torch.randint(0, tokenizer.vocab_size, (1, 50))  # example article length 50
target_ids = torch.randint(0, tokenizer.vocab_size, (1, 50))   # target summary tokens

# Convert article ids to embeddings
article_embeds = model.get_input_embeddings()(article_ids)  # shape [1, 50, embed_dim]

# Concatenate prompt and article embeddings
combined_embeds = torch.cat([prompt_embeds, article_embeds], dim=1)  # shape [1, 60, embed_dim]

# Loss function
loss_fn = torch.nn.CrossEntropyLoss()

# Optimiser
optimizer = torch.optim.Adam([prompt_embeds], lr=1e-3)

model.train()
for epoch in range(5):
    optimizer.zero_grad()
    # Forward pass using the combined embeddings
    outputs = model(inputs_embeds=combined_embeds)
    # Compute loss against the target summary (shifted by one for language modelling)
    logits = outputs.logits[:, len(prompt_text):, :]  # exclude prompt tokens from loss
    loss = loss_fn(logits.view(-1, logits.size(-1)), target_ids.view(-1))
    loss.backward()
    optimizer.step()
```

## Why it matters in interviews  
Interviewers test understanding of parameter‑efficient adaptation techniques. Prompt‑to‑prompt transfer demonstrates knowledge of optimisation in prompt space, trade‑offs with full fine‑tuning, and practical implementation. It also shows familiarity with concepts such as [prompt‑engineering fundamentals](/library/concepts/prompt-engineering-fundamentals/) and [parameter‑efficient fine‑tuning techniques](/library/concepts/parameter-efficient-fine-tuning-techniques/).  

## Related terms  
- **Prompt engineering** – manual design of prompts to elicit desired behaviour.  
- **Instruction tuning** – fine‑tuning the model on a dataset of instruction‑output pairs.  
- **Few‑shot prompting** – providing a few examples in the prompt to guide the model.  
- **Reinforcement learning from human feedback (RLHF)** – optimising prompts using reward signals.  
- **Prompt‑based few‑shot evaluation metrics** – metrics that assess prompt performance on few‑shot tasks.  

## Frequently asked questions  
### What is the difference between prompt‑tuning and full‑model fine‑tuning?  
Prompt‑tuning updates only the prompt embeddings, keeping the model weights frozen, which saves memory and training time. Full‑model fine‑tuning updates all weights, offering potentially higher performance but at a higher computational cost.  

### Can prompt‑to‑prompt transfer be used for multimodal tasks?  
Yes, if the LLM accepts multimodal inputs, the prompt can include special tokens that reference image or audio embeddings. The optimisation still operates on the prompt tokens while the model processes the multimodal data.  

### How does prompt‑tuning compare to RAG?  
RAG retrieves external documents and concatenates them with the prompt, whereas prompt‑tuning optimises the prompt itself without external retrieval. The two can be combined, but they address different adaptation strategies. For details, see [RAG vs fine‑tuning](/library/compare/rag-vs-fine-tuning/).
