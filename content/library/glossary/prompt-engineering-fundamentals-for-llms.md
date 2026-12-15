---
title: Prompt engineering fundamentals for LLMs
description: Learn how prompt design shapes LLM behaviour, with token‑budget examples, interview questions, and links to key concepts
track: llm-genai
updated: 2026-12-15
review: passed
---
Prompt design is the process of crafting input text that directs a large language model (LLM) to produce a desired output. It balances instruction clarity, context length, and token budget to maximise relevance and efficiency.  

## Explanation  
Prompt engineering leverages the LLM’s pre‑training objective of next‑token prediction: `P(x_t | x_1,…,x_{t-1})`. By shaping the preceding sequence, the model’s internal attention distribution is steered, influencing the probability mass over future tokens. The token budget, often capped at 4 k or 8 k for commercial APIs, limits how much context can be supplied; exceeding it truncates the prompt, potentially losing critical cues.  

Effective prompts use concise, unambiguous phrasing, explicit examples (few‑shot), and controlled formatting (e.g., numbered lists). They also consider tokenisation strategies: subword units can inflate token counts, so a prompt that appears short in characters may consume many tokens, reducing the space for the model’s response.  

## Example  
Suppose a 4 k token limit and a 512‑token response budget. A 200‑token prompt is safe.  
```python
# Use a tokenizer to get an accurate token count
import tiktoken
enc = tiktoken.encoding_for_model("gpt-3.5-turbo")

prompt = (
    "You are a legal assistant. Summarise the following contract clause in one sentence.\n"
    "Clause: The parties agree that any dispute arising under this agreement shall be resolved by arbitration in New York, "
    "subject to the rules of the American Arbitration Association.\n"
    "Answer:"
)

token_count = len(enc.encode(prompt))
print(token_count)  # token count for the prompt
```
The token count for this prompt is typically around 50–60 tokens, well below the 200‑token estimate.  

The prompt includes an explicit instruction, a single example clause, and a clear marker for the answer, keeping the token count well below the limit.  

## Why it matters in interviews  
Interviewers test a candidate’s ability to optimise prompts for accuracy and efficiency. Questions often probe trade‑offs between few‑shot vs zero‑shot, token budgeting, and decoding strategy selection. Demonstrating awareness of tokenisation, prompt length constraints, and how prompts influence the model’s attention demonstrates depth in LLM deployment.  

## Related terms  
- **Few‑shot Prompting** – providing a few examples to guide the model.  
- **Zero‑shot Prompting** – relying solely on the instruction without examples.  
- **Decoding Algorithms** – beam search, nucleus sampling, temperature control.  
- **Tokenisation Strategies** – subword, byte‑pair, SentencePiece.  
- **KV Cache** – caching key‑value pairs to speed inference.  
- **Prompt‑Tuning** – fine‑tuning a small prompt vector instead of the full model.  

## Frequently asked questions  
### What is the impact of token length on LLM output quality?  
Longer prompts give the model more context but consume the token budget, leaving fewer tokens for the response. Over‑long prompts can truncate important instructions, reducing output quality.  

### How do I choose between few‑shot and zero‑shot prompting?  
Few‑shot often yields higher accuracy when the task is complex or domain‑specific, but it uses more tokens. Zero‑shot is preferable when token budget is tight or the model is already well‑aligned to the task.  

### Can prompt engineering replace fine‑tuning?  
Prompt engineering can achieve competitive performance for many tasks, especially when data is scarce. However, for highly specialised domains or where consistent behaviour is critical, fine‑tuning may still be necessary.
