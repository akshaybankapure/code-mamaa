---
title: Perplexity
description: Learn the precise definition of perplexity, how it is computed from log‑likelihood, why tokenizer choice matters, and its limits as an LLM quality metric.
track: llm-genai
updated: 2026-12-08
review: passed
---
Perplexity is the exponentiation of the average negative log‑likelihood of a token sequence under a language model.

## Explanation
Perplexity measures how “surprised” a model is by the true next token. Formally, for a tokenised sequence `w1,…,wT` the per‑token cross‑entropy is `- (1/T) * sum_{t=1..T} log p(w_t | w_{<t})`. Perplexity is the exponential of this value: `perplexity = exp( - (1/T) * sum_t log p(w_t | w_<t) )`. A lower perplexity indicates higher probability assigned to the observed tokens.

Because the probability distribution is defined over the model’s vocabulary, the tokenisation scheme directly influences the probability values. Changing from a byte‑pair encoding (BPE) with 30 k tokens to a character‑level tokenizer with 256 tokens will alter both the sequence length `T` and the per‑token probabilities, making perplexities incomparable across tokenizers.

## Example
```python
import torch, math

logits = torch.tensor([[2.0, 0.5, -1.0]])   # vocab size 3
probs = torch.softmax(logits, dim=-1)
target = torch.tensor([0])                # true token index

neg_log_likelihood = -torch.log(probs[0, target])
perplexity = math.exp(neg_log_likelihood.item())
print(perplexity)   # ≈ 1.27
```
In this toy example the model assigns probability ≈ 0.785 to the correct token, giving a per‑token perplexity of about 1.27.

## Why it matters in interviews
Interviewers often ask candidates to interpret perplexity scores or compare models using this metric. Understanding its definition, tokenizer dependence, and why it cannot be the sole quality indicator demonstrates depth in language‑model evaluation.

## Related terms
- **Cross‑entropy loss** – the un‑exponentiated average negative log‑likelihood; perplexity is its exponential.  
- **BLEU score** – a reference‑based metric for generation quality; evaluates output similarity rather than model confidence.  
- **Tokenisation** – the process of converting text to discrete symbols; directly affects perplexity values.  
- **Calibration** – alignment between predicted probabilities and observed frequencies; a model can have low perplexity yet be poorly calibrated.  
- **Log‑likelihood** – the raw sum of log probabilities; useful for maximum‑likelihood training but not human‑readable.  

## Frequently asked questions

### How does sequence length affect perplexity?
Perplexity averages over tokens, so longer sequences do not inherently increase the value. However, longer sequences often contain more rare tokens, which can raise the average negative log‑likelihood and thus the perplexity.

### Can I compare perplexities of two models trained on different tokenisers?
No. Different tokenisers change both vocabulary size and token boundaries, altering the probability distribution. Comparisons are only meaningful when the same tokenisation pipeline is used.

### Why is perplexity insufficient as the only metric for LLM quality?
Perplexity reflects how well a model predicts the next token in a held‑out corpus, but it does not capture factual correctness, coherence, or task‑specific performance. Metrics such as BLEU, ROUGE, or human evaluation are needed for generation quality, and downstream task metrics are required for specialised applications.
