---
title: Prompt‑based data augmentation for NLP
description: Learn how prompt‑based data augmentation creates synthetic NLP data, its mechanics, code example, interview relevance, and related concepts.
track: llm-genai
updated: 2026-12-12
review: passed
---
Prompt‑based data augmentation is a technique that uses a language model to generate synthetic text samples by conditioning on carefully crafted prompts. The synthetic data is then mixed with real data to improve model robustness and generalisation.  

## Explanation  
Prompt‑based augmentation relies on the generative capacity of large language models (LLMs). A prompt can be a template, a partial sentence, or a set of instructions that steer the model toward producing diverse outputs. The diversity is controlled by decoding strategies such as temperature or nucleus sampling, e.g. `temperature = 0.8` increases randomness while `top_p = 0.9` limits the token pool to the most probable 90 % of the distribution.  

The synthetic dataset can be viewed as a mixture:  
`augmented_data = real_data ∪ { (x_i, y_i) | x_i ~ p_model(prompt) }`.  
The model distribution `p_model` is conditioned on the prompt, so the synthetic samples inherit the statistical properties of the prompt while introducing controlled variation.  

## Example  
Suppose we have a sentiment analysis dataset with 1 000 labelled reviews. We want to augment it with negative reviews.  
```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = "Write a negative review about a smartphone: "
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(
    **inputs,
    max_new_tokens=50,
    temperature=0.9,
    top_p=0.95,
    do_sample=True,
    num_return_sequences=5
)
texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
print(texts)
```
The five generated reviews can be labelled as negative and added to the training set, increasing the effective size by 5 samples and improving robustness to sentiment shifts.  

## Why it matters in interviews  
Interviewers often ask how to handle data scarcity or class imbalance. Prompt‑based augmentation demonstrates a modern, scalable solution that leverages LLMs without retraining. It also shows familiarity with decoding controls and the trade‑off between diversity and quality.  

## Related terms  
- **Prompt engineering fundamentals** – Designing prompts to elicit desired outputs.  
- **Decoding algorithms for text generation** – Strategies (greedy, beam, nucleus) that affect sample diversity.  
- **Parameter‑efficient fine‑tuning techniques** – Alternatives to full fine‑tuning that can be combined with augmentation.  
- **Adversarial robustness in LLMs** – Augmentation can expose models to harder examples.  
- **RAG vs fine‑tuning** – Retrieval‑augmented generation versus data augmentation.  
- **Tokenisation strategies in LLMs** – Token granularity impacts prompt length and generation quality.  

## Frequently asked questions  
### How does prompt‑based augmentation differ from data‑augmentation via back‑translation?  
Back‑translation rewrites text via a translation cycle, preserving semantics. Prompt‑based augmentation can create entirely new sentences that may diverge semantically but stay within the target distribution, offering greater diversity.  

### Can synthetic data introduce bias?  
Yes, if the prompt or the LLM reflects existing biases, the synthetic samples will propagate them. Careful prompt design and bias‑mitigation checks are essential.  

### Is prompt‑based augmentation suitable for low‑resource languages?  
It can help, but the LLM must be pre‑trained on the target language. Otherwise, the generated text may be low quality or contain mistranslations.
