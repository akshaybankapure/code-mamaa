---
title: Prompt engineering fundamentals
description: Learn how prompt design influences LLM outputs, covering tokenisation, temperature, few‑shot prompting, common pitfalls, and interview‑ready explanations.
track: llm-genai
updated: 2026-12-14
review: passed
---
Large language models generate text conditioned on the prompt you supply; the prompt determines the distribution over possible continuations. Mastering prompt engineering lets you steer model behaviour, improve reliability, and reduce the need for expensive fine‑tuning, which is why interviewers probe it heavily for LLM‑focused roles.  

## Intuition  

Think of an LLM as a stochastic autocomplete engine. The prompt is the “context window” that the model reads before sampling the next token. Small changes—adding a clarifying phrase, reordering examples, or tweaking decoding parameters—can shift the probability mass from generic filler to a precise answer. Prompt engineering is therefore a form of “soft‑programming”: you encode task instructions, constraints, and demonstrations in natural language so the model behaves as if it had been explicitly trained for the task.  

## How it works  

1. **Tokenisation** – The raw prompt string is split into tokens using a deterministic algorithm (e.g., byte‑pair encoding). Each token maps to an embedding vector `e_i`. The sequence length `L` must fit the model’s context limit.  

2. **Embedding and positional encoding** – For each token `t_i`, the model adds a positional encoding `p_i` to `e_i`. The sum `x_i = e_i + p_i` is fed into the Transformer stack.  

3. **Transformer forward pass** – The stack produces hidden states `h_i`. The final hidden state for the last token (`h_L`) is projected to logits over the vocabulary: `logits = h_L · W_vocab + b`.  

4. **Decoding distribution** – Convert logits to probabilities with softmax: `p(token_k) = exp(logits_k) / Σ_j exp(logits_j)`.  

5. **Temperature scaling** – Adjust the sharpness of the distribution: `p_T(token_k) = exp(logits_k / T) / Σ_j exp(logits_j / T)`.  
   * `T < 1` makes high‑probability tokens even more likely (more deterministic).  
   * `T > 1` flattens the distribution (more diverse).  

6. **Sampling strategy** – Common algorithms include greedy (pick argmax), top‑k (restrict to `k` highest probabilities), and nucleus/top‑p (restrict to smallest set with cumulative probability ≥ `p`). These are described in [Decoding algorithms for text generation](/library/concepts/decoding-algorithms-for-text-generation/).  

7. **Few‑shot prompting** – The prompt contains `N` example input–output pairs followed by a new input. The model treats the examples as part of its context, effectively performing in‑context learning. The probability of the correct continuation is boosted because the pattern has been demonstrated.  

Key formulas (plain text):  

- `softmax(z)_i = exp(z_i) / sum_j exp(z_j)`  
- `temperature_scaled(z, T)_i = exp(z_i / T) / sum_j exp(z_j / T)`  

## Worked example  

Suppose we want the model to translate English to French using a few‑shot prompt.  

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"          # small model for illustration
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

prompt = """Translate English to French.
English: I love coffee.
French: J'aime le café.
English: The sky is blue.
French:"""

inputs = tokenizer(prompt, return_tensors="pt")
# temperature 0.7, top-p 0.9
output = model.generate(
    **inputs,
    max_new_tokens=20,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id,
)

print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The prompt contains two demonstrations. The exact token count depends on the tokenizer; for GPT‑2 this prompt is roughly 40‑50 tokens, well within the model’s context window. With `temperature=0.7` the distribution is slightly sharpened, reducing random artefacts while still allowing variation. Because GPT‑2 is not a translation model, the generated continuation may be a French‑like sentence but is not guaranteed to be a correct translation; results can vary.  

## When to use it and trade‑offs  

| Scenario                              | Prompt design tip                              | Trade‑off |
|--------------------------------------|-----------------------------------------------|-----------|
| Simple classification (e.g., sentiment) | Use a zero‑shot instruction like “Classify the sentiment:” | Minimal latency, but lower accuracy than few‑shot |
| Complex reasoning or chain‑of‑thought | Include explicit reasoning steps in examples (CoT prompting) | Longer prompts consume more context; may need larger model |
| Low‑resource domain adaptation        | Provide 3–5 domain‑specific input–output pairs | Improves performance without fine‑tuning; limited by context window |
| Controlling output style (tone, length) | Add style constraints (“Answer in 2 sentences, formal tone”) | Constraints can be ignored if model’s prior dominates |
| Reducing randomness for reproducibility | Set `temperature ≤ 0.5` and use greedy or low `top_k` | Less diverse output, higher chance of deterministic errors |

## Common mistakes  

1. **Exceeding the context window** – Adding too many examples pushes the actual query out of the model’s attention, causing it to ignore the task.  
2. **Inconsistent formatting** – Mixing bullet styles or punctuation confuses the pattern the model extracts, lowering few‑shot efficacy.  
3. **Over‑reliance on temperature** – Setting `T` too low can make the model overly deterministic, often repeating high‑probability tokens and reducing diversity; it does not directly cause hallucinations.  
4. **Neglecting tokenisation effects** – Rare words may be split into sub‑tokens, altering the perceived length of examples and affecting probability mass. Review tokenisation with the appropriate strategy page.  
5. **Assuming few‑shot works for all tasks** – Tasks requiring external knowledge (e.g., up‑to‑date facts) still need retrieval‑augmented generation or fine‑tuning.  

## How interviewers test this  

*Typical questions*  

- **“Explain how temperature influences the output distribution.”**  
  *Strong answer*: Define softmax, show the temperature scaling formula, discuss `T < 1` vs `T > 1`, and illustrate that lowering `T` increases the relative probability of the most likely tokens while raising `T` spreads probability more evenly.  

- **“What is tokenisation and why does it matter for prompting?”**  
  *Strong answer*: Describe deterministic splitting, mention BPE or WordPiece, explain that token count determines context usage and can affect probability of rare words. Reference the tokenisation strategies page if needed.  

- **“Design a few‑shot prompt for a math word‑problem solver and explain why you chose that format.”**  
  *Strong answer*: Show a prompt with two solved examples, maintain identical phrasing, keep each example on its own line, and argue that the model learns the mapping pattern.  

*Follow‑ups*  

- Ask to compare few‑shot vs zero‑shot performance on a given benchmark.  
- Request the effect of changing `top_k` while keeping temperature constant.  
- Probe understanding of KV cache impact on repeated prompting (link to KV cache page).  

## Frequently asked questions  

### How many examples are optimal for few‑shot prompting?  
Usually 2–5 examples balance pattern clarity and context consumption. More examples can help but risk exceeding the window, especially on smaller models.  

### Does a lower temperature guarantee correct answers?  
No. Lower temperature makes the model more deterministic, but if the highest‑probability token is wrong, the error is reinforced. Accuracy depends on the underlying probability distribution, not just temperature.  

### Can I use a prompt to control token length?  
You can add explicit instructions (“Answer in 50 words or fewer”), but the model may still overshoot. Combining length constraints with a `max_new_tokens` limit in the generation call is more reliable.  

### What is the difference between top‑k and nucleus (top‑p) sampling?  
Top‑k truncates to the `k` most probable tokens regardless of their cumulative probability. Top‑p includes the smallest set of tokens whose cumulative probability exceeds `p`. Top‑p adapts to distribution shape, often yielding more natural diversity.  

### When should I prefer fine‑tuning over prompt engineering?  
If the task requires consistent high accuracy, large context, or domain‑specific knowledge that cannot be demonstrated in a few examples, fine‑tuning (or parameter‑efficient methods) is preferable. Prompt engineering excels for rapid prototyping and low‑resource scenarios.  

### How does tokenisation affect temperature scaling?  
Since temperature operates on logits per token, splitting a word into many sub‑tokens spreads probability mass across them. This can make the effective temperature feel higher for rare words, leading to more variability in the generated surface form.  

---  

Understanding prompt engineering fundamentals equips you to extract reliable behaviour from LLMs without costly model updates, a skill that senior engineers are expected to demonstrate in technical interviews.
