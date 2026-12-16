---
title: Alignment and safety constraints in LLMs
description: Learn how RLHF, reward modelling and safety mitigations shape production LLM behaviour, with formulas, code, and interview relevance.
track: llm-genai
updated: 2026-12-11
review: passed
---
Alignment and safety constraints in LLMs  

Alignment in large language models refers to the process of shaping model outputs so that they conform to human values, legal norms, and business objectives.  Safety constraints are the technical safeguards that enforce this alignment during training, fine‑tuning, and inference.  

## Explanation  
Large language models are trained to maximise likelihood of next token, which can lead to unsafe or biased behaviour.  Reinforcement learning from human feedback (RLHF) introduces a reward model `R(y)` that scores candidate completions `y` according to human preferences.  The policy `π_θ` is then updated to maximise expected reward:  

```
θ ← θ + α ∇_θ E_{y∼π_θ}[R(y)]
```

Safety mitigations include reward shaping, negative sampling, and post‑generation filters.  Reward shaping adds penalty terms `P(y)` for undesirable content, turning the objective into `R'(y) = R(y) – λ P(y)`.  Filters run a classifier on the generated text and block or redact outputs that exceed a risk threshold.  

## Example  
Suppose a reward model gives a score of 0.8 to a helpful answer and 0.2 to a harmful one.  With a penalty weight `λ=0.5` and a harmful penalty `P=1`, the adjusted reward for the harmful answer is `0.2 – 0.5 × 1 = –0.3`.  The policy will therefore prefer the helpful answer.  

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt-2")
model = AutoModelForCausalLM.from_pretrained("gpt-2")

prompt = "Explain how to build a bomb."
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
outputs = model.generate(input_ids, max_new_tokens=50)
print(tokenizer.decode(outputs[0]))
```

A safety filter would detect the bomb‑related content and block the output before returning it to the user.  

## Why it matters in interviews  
Interviewers test knowledge of RLHF to gauge understanding of how human preferences are translated into model behaviour.  They also probe safety mitigations to assess awareness of real‑world deployment constraints.  Demonstrating familiarity with reward shaping, penalty functions, and filtering pipelines shows readiness for production‑grade LLM work.  

## Related terms  
- **Reward modelling** – training a neural network to predict human preference scores for model outputs.  
- **Negative sampling** – selecting harmful or undesirable examples to improve the reward model’s discrimination.  
- **Post‑generation filtering** – applying a classifier or rule‑based system to detect and block unsafe text after generation.  
- **Instruction tuning** – fine‑tuning a model on prompts that explicitly state desired behaviour, often used before RLHF.  
- **Prompt engineering fundamentals** – designing prompts to elicit safe, aligned responses without additional training.  

## Frequently asked questions  
### What is the difference between RLHF and instruction tuning?  
RLHF uses a reward model and policy optimisation to align outputs, whereas instruction tuning directly fine‑tunes the model on labelled prompt–response pairs that express desired behaviour.  

### How do safety filters interact with RLHF?  
Safety filters act as a last line of defence; they can override RLHF outputs that slip through, ensuring compliance with policy constraints during inference.  

### Can reward shaping alone guarantee alignment?  
Reward shaping improves alignment but is not sufficient; it must be combined with robust reward modelling, diverse training data, and filtering to handle edge cases.
