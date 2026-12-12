---
title: LLM token budget and cost optimisation
description: Learn how token limits, cost per token and optimisation techniques affect LLM usage, with examples and interview relevance.
track: llm-genai
updated: 2026-12-11
review: passed
---
LLM token budget refers to the maximum number of tokens that can be processed in a single request, while cost optimisation seeks to minimise the number of tokens used without sacrificing output quality.  

## Explanation  
Tokens are the atomic units of text that an LLM consumes; they can be words, sub‑words or punctuation. The token budget is set by the model provider (e.g., 8192 tokens for GPT‑4, 128k for GPT‑4 Turbo) and includes both the prompt and the generated completion.  
Cost per token is usually expressed in dollars or cents per thousand tokens (e.g., $0.03 per 1k tokens). The total cost for a request is  
`cost = (prompt_tokens + completion_tokens) * price_per_1k / 1000`.  
Reducing token count can be achieved by concise prompting, summarisation, or using retrieval‑augmented generation (RAG) to supply only relevant context.  

## Example  
Suppose a model charges $0.02 per 1k tokens. A 200‑token prompt that generates a 800‑token answer costs  
`(200 + 800) * 0.02 / 1000 = $0.02`.  
If the prompt is shortened to 100 tokens and the answer trimmed to 600 tokens, the cost becomes  
`(100 + 600) * 0.02 / 1000 = $0.014`.  
A Python snippet to compute this:  

```python
prompt_tokens = 200
completion_tokens = 800
price_per_1k = 0.02
cost = (prompt_tokens + completion_tokens) * price_per_1k / 1000
print(cost)  # 0.02
```  

## Why it matters in interviews  
Interviewers test candidates on their ability to design cost‑effective LLM pipelines, often asking how to handle token limits in production. Demonstrating knowledge of token budgeting, pricing formulas and optimisation strategies signals practical readiness for real‑world deployments.  

## Related terms  
- **Prompt engineering fundamentals** – techniques to craft concise, effective prompts.  
- **Tokenisation strategies in LLMs** – methods for splitting text into tokens, affecting budget.  
- **Decoding algorithms for text generation** – influence on token length and quality.  
- **RAG vs fine‑tuning** – trade‑offs between retrieval‑augmented generation and model adaptation.  
- **KV cache in LLM inference explained** – how cached key‑value pairs reduce recomputation.  
- **LLM inference optimisation** – broader set of techniques to speed and cheapen inference.  

## Frequently asked questions  
### What is a token in an LLM?  
A token is a sub‑word unit produced by the model’s tokenizer; it may be a full word or a fragment, depending on the language and model.  

### How do I calculate the cost of an LLM request?  
Use `cost = (prompt_tokens + completion_tokens) * price_per_1k / 1000`, substituting the provider’s price per 1k tokens.  

### Can I bypass token limits by chunking the input?  
Chunking can help stay within limits, but each chunk incurs its own prompt and completion tokens, so overall cost may rise unless the chunks are highly focused.
