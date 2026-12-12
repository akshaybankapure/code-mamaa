---
title: Domain‑specific LLM fine‑tuning pipelines
description: Learn how to curate, tokenise and evaluate data for domain‑specific LLM fine‑tuning in fields like medicine or law, with practical examples and interview...
track: llm-genai
updated: 2026-12-12
review: passed
---
A domain‑specific LLM fine‑tuning pipeline transforms raw, specialised text into a model that can generate or understand content accurately within a particular field. It involves careful data curation, tokenisation that respects domain terminology, and evaluation that measures both linguistic fidelity and domain‑specific correctness.  

## Explanation  
Data curation starts with selecting high‑quality, annotated corpora that cover the target domain’s terminology, style, and regulatory constraints. For medicine, this might mean de‑identified clinical notes and peer‑reviewed papers; for law, court opinions and statutes. After cleaning, the text is split into training, validation, and test sets with stratified sampling to preserve rare sub‑domains.  

Tokenisation must honour domain tokens that standard subword vocabularies miss. A common approach is to extend the tokenizer’s vocabulary with domain‑specific tokens, e.g. `["EHR", "ICD‑10", "HIV"]`. The tokenizer then maps each token to an integer ID, producing sequences `x = [id_1, id_2, …, id_n]`. The model’s loss is computed over these IDs, typically using cross‑entropy:  
`loss = -log softmax(z_i)[target]` where `z_i` is the logits for token `i` and `target` is the ground‑truth token ID.  

Evaluation combines standard perplexity with domain‑specific metrics. Perplexity, `exp(average cross‑entropy)`, measures fluency, while a medical accuracy metric might count correct diagnoses or drug names.  

## Example  
Suppose we fine‑tune a 13B LLaMA model on 10 k clinical notes.  

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import Dataset

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-13b-hf")
# add domain token
tokenizer.add_tokens(["[EHR]"])
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-13b-hf")
model.resize_token_embeddings(len(tokenizer))

train_enc = tokenizer(train_texts, truncation=True, padding=True, return_tensors="pt")
val_enc = tokenizer(val_texts, truncation=True, padding=True, return_tensors="pt")

# Convert the tokenized tensors to Hugging Face Datasets
train_dataset = Dataset.from_dict(train_enc)
val_dataset = Dataset.from_dict(val_enc)

args = TrainingArguments(
    output_dir="finetuned_medical",
    per_device_train_batch_size=2,
    learning_rate=5e-5,
    num_train_epochs=3,
    evaluation_strategy="epoch",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()

# Evaluate perplexity on the test set
eval_results = trainer.evaluate()
perplexity = exp(eval_results["eval_loss"])
# A domain‑specific accuracy metric might be
accuracy = correct_diagnoses / total_cases
```

After training, evaluate perplexity on the test set: `perplexity = exp(trainer.evaluate()['eval_loss'])`. A domain‑specific accuracy metric might be `accuracy = correct_diagnoses / total_cases`.  

## Why it matters in interviews  
Interviewers will ask how you handle data quality, tokenisation, and evaluation for niche domains. Demonstrating a pipeline that balances model capacity with privacy, uses domain‑aware tokenisers, and reports both perplexity and domain‑specific metrics shows depth. Knowing the trade‑offs between full‑model fine‑tuning and parameter‑efficient methods is also critical.  

## Related terms  
- **Parameter‑efficient fine‑tuning techniques** – methods like LoRA that adapt only a subset of weights.  
- **Tokenisation strategies in LLMs** – approaches to build or extend vocabularies for specialised terms.  
- **Perplexity** – a measure of how well a model predicts a test set.  
- **Prompt engineering fundamentals** – crafting inputs to guide model behaviour.  
- **RAG vs fine‑tuning** – comparing retrieval‑augmented generation to model adaptation.  

## Frequently asked questions  
### What is the difference between domain‑specific tokenisation and standard tokenisation?  
Standard tokenisers split text into subwords based on frequency in a general corpus. Domain‑specific tokenisation adds or replaces tokens to capture specialised terminology, reducing out‑of‑vocabulary rates and improving semantic fidelity.  

### How do I ensure patient privacy when fine‑tuning on medical data?  
Apply de‑identification, redact PHI, and use differential privacy techniques during training. Also consider federated learning or on‑premises training to keep data local.  

### Should I evaluate with only perplexity?  
No. Perplexity measures fluency but not correctness. Combine it with domain‑specific accuracy, F1 on entity recognition, or legal entailment scores to assess real‑world performance.
