---
title: Prompt engineering fundamentals
description: Learn how to craft effective prompts, use templates, and assess prompt quality for LLM interviews, with concrete examples and key concepts.
track: llm-genai
updated: 2026-12-11
review: passed
---
Prompt engineering fundamentals  
A prompt is the input text that conditions a language model to produce a desired output. Prompt engineering is the systematic design and optimisation of this input to maximise relevance, accuracy, and efficiency.  

## Explanation  
Prompt engineering blends linguistic precision with model behaviour. A well‑structured prompt can be viewed as a conditional probability query:  
`P(output | prompt)`.  
The prompt defines the conditioning context; the model samples from the learned distribution to generate the output.  
Key techniques include instruction framing, few‑shot examples, and token‑budget management. The choice of tokenisation strategy and decoding algorithm (greedy, top‑k, nucleus) directly influences the entropy of the generated sequence.  

## Example  
Suppose we want a model to summarise a paragraph.  
```python
prompt = (
    "You are a concise summariser. Summarise the following paragraph in two sentences:\n"
    "Paragraph: The rapid expansion of cloud services has led to increased demand for efficient data centres. "
    "Researchers are exploring green energy solutions to reduce carbon footprints.\n"
    "Summary:"
)
```
If the model has a token limit of 2048, the prompt uses about 39 tokens, leaving roughly 2009 tokens for the summary.  

## Why it matters in interviews  
Interviewers assess a candidate’s ability to translate task requirements into effective prompts, balancing brevity with clarity. Demonstrating knowledge of prompt templates, few‑shot strategies, and evaluation metrics shows mastery of LLM behaviour.  

## Related terms  
- **Few‑shot Prompting** – providing a small number of examples to guide the model.  
- **Instruction Tuning** – fine‑tuning a model on a dataset of instructions and responses.  
- **Decoding Algorithm** – the method (e.g., top‑k, nucleus) used to sample tokens.  
- **Prompt Injection** – malicious manipulation of prompts to alter model output.  
- **Prompt‑Tuning** – training a small prompt vector while keeping the base model frozen.  
- **RAG vs Fine‑tuning** – comparing retrieval‑augmented generation to full model fine‑tuning.  

## Frequently asked questions  
### What is the difference between prompt engineering and instruction tuning?  
Prompt engineering adjusts only the input text, keeping the model weights unchanged. Instruction tuning retrains the model on a curated instruction‑response dataset, altering its internal parameters.  

### How do I evaluate prompt quality?  
Use metrics such as perplexity, BLEU, or task‑specific accuracy. Run ablation studies by varying prompt length, example count, or wording to measure impact on output quality.  

### Can I automate prompt optimisation?  
Yes, techniques like prompt‑based few‑shot evaluation metrics or reinforcement learning for dialogue agents can search prompt spaces, but human insight remains critical for domain‑specific nuances.
