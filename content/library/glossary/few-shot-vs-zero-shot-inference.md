---
title: Few‑shot vs zero‑shot inference
description: Learn how few‑shot and zero‑shot inference differ, see code examples, and understand why these settings matter in LLM interviews.
track: llm-genai
updated: 2026-12-11
review: flagged
---
Few‑shot inference supplies a small set of labelled examples in the prompt to guide a large language model (LLM) toward a target task. Zero‑shot inference asks the model to perform the task without any task‑specific examples, relying solely on the prompt’s description.  

## Explanation  
In few‑shot, the prompt contains *k* demonstration pairs:  
`prompt = "Q: <question1> A: <answer1> Q: <question2> A: <answer2> ... Q: <new question> A:"`  
The model learns a conditional distribution `P(A|Q, demonstrations)` that is conditioned on the few examples.  
Zero‑shot omits demonstrations:  
`prompt = "Translate the following sentence from English to French: <sentence>"`  
The model must infer the mapping from the task description alone.  

## Example  
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

# Few‑shot prompt
few_shot = (
    "Q: What is the capital of France?\n"
    "A: Paris\n"
    "Q: What is 2+2?\n"
    "A: 4\n"
    "Q: What is the capital of Spain?\n"
    "A:"
)

input_ids = tokenizer(few_shot, return_tensors="pt").input_ids
output = model.generate(input_ids, max_new_tokens=10)
print(tokenizer.decode(output[0], skip_special_tokens=True))

# Zero‑shot prompt
zero_shot = "Translate the following sentence from English to French: The cat sits on the mat."
input_ids = tokenizer(zero_shot, return_tensors="pt").input_ids
output = model.generate(input_ids, max_new_tokens=20)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```
The few‑shot example provides explicit answer patterns, while the zero‑shot example relies on the model’s pre‑training to perform translation.  

## Why it matters in interviews  
Interviewers often ask candidates to design prompts that elicit correct behaviour from an LLM. Understanding the trade‑offs between few‑shot and zero‑shot—such as prompt length, token budget, and inference speed—helps candidates optimise performance under constraints. Demonstrating knowledge of how few‑shot can improve accuracy on niche tasks, while zero‑shot keeps prompts concise, shows practical grasp of LLM deployment.  

## Related terms  
- **Prompt engineering fundamentals** – structuring prompts to maximise model output quality.  
- **Decoding algorithms for text generation** – strategies (greedy, beam, top‑k) that influence few‑shot vs zero‑shot results.  
- **Tokenisation strategies in LLMs** – affect how many tokens a few‑shot prompt consumes.  
- **KV cache in LLM inference explained** – reuses key‑value pairs across tokens, relevant when generating long few‑shot prompts.  
- **Prompt‑based few‑shot evaluation metrics** – quantify performance gains from demonstrations.  

## Frequently asked questions  

### What is the typical token budget for a few‑shot prompt?  
A few‑shot prompt usually keeps demonstrations to 5–10 tokens each to stay within a 2048‑token limit for most models; exceeding this can cause truncation or slower inference.  

### Can zero‑shot ever outperform few‑shot?  
Yes, if the task is well‑represented in the model’s pre‑training data, zero‑shot can match or exceed few‑shot, especially when demonstrations add noise or bias.  

### How does few‑shot affect model latency?  
Adding demonstrations increases input length, which raises token‑level computation time and memory usage. Efficient few‑shot designs balance accuracy gains against latency penalties.
