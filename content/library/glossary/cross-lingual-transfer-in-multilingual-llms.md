---
title: Cross‑lingual transfer in multilingual LLMs
description: Learn how multilingual LLMs perform zero‑shot cross‑lingual classification on XNLI, the evaluation metric, and interview relevance.
track: llm-genai
updated: 2026-12-12
review: passed
---
Zero‑shot cross‑lingual classification is the task of predicting labels for sentences in a target language using a model trained only on a source language, typically evaluated on the XNLI benchmark.  

## Explanation  
In zero‑shot cross‑lingual classification the model receives an input sentence `x` in language `L_t` and outputs a probability distribution over class labels `y ∈ {entailment, neutral, contradiction}`. The model is trained on parallel data or a monolingual corpus in a source language `L_s` (often English) and then applied directly to `L_t` without further fine‑tuning. The evaluation metric is the standard accuracy:  

accuracy = (number of correct predictions) / (total number of examples).  

The XNLI dataset contains 15,000 validation and 15,000 test examples per language, covering 15 target languages.  

## Example  
```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
model = AutoModelForSequenceClassification.from_pretrained("xlm-roberta-base", num_labels=3)

sentence = "El perro corre rápido."  # Spanish
inputs = tokenizer(sentence, return_tensors="pt", truncation=True)
logits = model(**inputs).logits
probs = torch.softmax(logits, dim=-1)
label = torch.argmax(probs).item()
print(label)  # 0: entailment, 1: neutral, 2: contradiction
```

Assuming the true label is `neutral`, if the model predicts `neutral` the accuracy contribution is 1; otherwise 0.  

## Why it matters in interviews  
Interviewers ask about zero‑shot cross‑lingual transfer to assess understanding of multilingual embeddings, tokenisation, and evaluation protocols. Demonstrating knowledge of XNLI’s structure and how to compute accuracy shows practical experience with multilingual benchmarks.  

## Related terms  
- **Multilingual embeddings** – shared vector space across languages.  
- **Cross‑lingual transfer** – applying knowledge from one language to another.  
- **XNLI** – cross‑lingual natural language inference benchmark.  
- **Prompt engineering fundamentals** – techniques to elicit desired outputs from LLMs.  
- **Tokenisation strategies in LLMs** – handling subword units across languages.  

## Frequently asked questions  
### What is the difference between zero‑shot and few‑shot cross‑lingual classification?  
Zero‑shot uses no target‑language examples; few‑shot uses a handful (typically 1–5) labelled examples to adapt the model.  

### How does tokenisation affect zero‑shot performance?  
Subword tokenisers like SentencePiece map rare words to shared subwords, enabling the model to recognise cognates and shared morphology across languages, improving transfer.  

### Can we improve zero‑shot accuracy without fine‑tuning?  
Yes, techniques such as prompt‑tuning, instruction‑tuning, or adding language‑specific adapters can boost performance while keeping the base model frozen.
