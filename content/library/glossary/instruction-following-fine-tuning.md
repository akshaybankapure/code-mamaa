---
title: Instruction‑following fine‑tuning
description: Learn how instruction‑following fine‑tuning adapts LLMs to follow user prompts, the loss functions used, and key evaluation metrics for interview readiness
track: llm-genai
updated: 2026-12-11
review: passed
---
Instruction‑following fine‑tuning is a supervised training step that adapts a pre‑trained language model to generate responses that align with explicit user instructions. The model is exposed to pairs of prompts and desired completions, learning to map input instructions to appropriate outputs.  

## Explanation  
The core objective is to minimise cross‑entropy loss between the model’s predicted token distribution and the target token sequence. For a target sequence \(y = (y_1,\dots,y_T)\) and model logits \(z_t\), the loss is  
`loss = -sum_t log( softmax(z_t)[y_t] )`.  
Training proceeds with gradient descent, often using AdamW and a cosine‑annealed learning rate schedule. Regularisation techniques such as weight decay and dropout are applied to prevent overfitting to the instruction set.  

Evaluation goes beyond perplexity; common metrics include BLEU, ROUGE, and task‑specific accuracy. For open‑ended dialogue, human‑judged relevance and safety scores are used, while automated benchmarks like the LAMBADA or GSM‑8K datasets provide quantitative comparisons.  

## Example  
Suppose we fine‑tune a 125M‑parameter GPT‑2 on 10 k instruction‑completion pairs.  
```python
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, Trainer, TrainingArguments

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

# Tokenise the instruction‑completion pairs
train_enc = tokenizer(
    ["What is the capital of France? → Paris."] * 10000,
    return_tensors="pt",
    padding=True,
    truncation=True,
)

# For language‑modeling, the labels are the same as the input ids
train_enc["labels"] = train_enc["input_ids"].clone()

# Convert to a Dataset that Trainer can consume
train_dataset = torch.utils.data.TensorDataset(
    train_enc["input_ids"],
    train_enc["attention_mask"],
    train_enc["labels"],
)

training_args = TrainingArguments(
    output_dir="/tmp/gpt2-finetune",
    per_device_train_batch_size=8,
    num_train_epochs=3,
    learning_rate=5e-5,
    weight_decay=0.01,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)

trainer.train()
```
After training, the model’s perplexity on a held‑out instruction set typically decreases, and BLEU scores often improve, reflecting better alignment with the instruction distribution.  

## Why it matters in interviews  
Interviewers probe your grasp of how instruction tuning differs from generic fine‑tuning and from retrieval‑augmented generation. They expect you to discuss loss functions, regularisation, and evaluation metrics, and to justify choices such as learning‑rate schedules or dataset curation. Demonstrating familiarity with practical code, as shown above, signals readiness for production‑grade LLM work.  

## Related terms  
- **Prompt engineering fundamentals** – designing input prompts to elicit desired outputs.  
- **Parameter‑efficient fine‑tuning techniques** – methods like LoRA that adjust only a subset of weights.  
- **RAG vs fine‑tuning** – comparing retrieval‑augmented generation to model adaptation.  
- **Prompt‑tuning versus fine‑tuning trade‑offs** – trade‑offs between speed, memory, and performance.  
- **Decoding algorithms for text generation** – sampling, beam search, nucleus sampling.  

## Frequently asked questions  
### What is the difference between instruction tuning and prompt engineering?  
Instruction tuning modifies the model weights to better follow prompts, whereas prompt engineering tweaks the prompt text itself without changing the model.  

### How do you prevent overfitting during instruction fine‑tuning?  
Use weight decay, dropout, early stopping, and a validation set that reflects the target instruction distribution.  

### Can instruction tuning be combined with RAG?  
Yes, instruction‑tuned models can still retrieve external knowledge; the two approaches are complementary rather than mutually exclusive.
