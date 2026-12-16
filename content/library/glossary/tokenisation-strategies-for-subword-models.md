---
title: Tokenisation strategies for subword models
description: Learn how BPE, WordPiece and SentencePiece tokenisers split text, their vocab sizes, OOV handling and interview questions for LLMs
track: llm-genai
updated: 2026-12-11
review: passed
---
Tokenisers convert raw text into integer IDs that a language model can process. Sub‑word tokenisers such as BPE, WordPiece and SentencePiece build a fixed‑size vocabulary from frequent character sequences, allowing unseen words to be represented as a combination of known sub‑words.  

## Explanation  
BPE (Byte‑Pair Encoding) starts from a character set and iteratively merges the most frequent pair of symbols. After *n* merges a vocabulary of size *V* ≈ *n* + |alphabet| is obtained. WordPiece is similar but adds a special prefix (e.g., `▁`) to denote word boundaries and optimises merges using a likelihood criterion. SentencePiece treats the input as a raw byte string, learns a unigram language model over sub‑word units, and selects a set of tokens that maximise the probability of the corpus. All three produce sub‑word vocabularies typically ranging from 30k to 50k tokens for English LLMs.  

OOV (out‑of‑vocabulary) words are handled by decomposing them into the smallest possible sub‑words that exist in the vocabulary. If a character never appears, the tokeniser falls back to a special unknown token (e.g., `<unk>`). This guarantees that every input can be tokenised, but the granularity of the sub‑words affects downstream performance and model size.  

## Example  
```python
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

# Simple BPE example
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=10, special_tokens=["<unk>", "<s>", "</s>"])
tokenizer.train_from_iterator(["hello world", "worldwide"], trainer)

print(tokenizer.encode("hello universe").tokens)
# The output will be a list of sub‑word tokens, e.g. ['hello', '<unk>'] if the word
# 'universe' is not in the vocabulary, or a split into available sub‑words.
```
Here the vocab is only 10 tokens; the word “universe” is split into known sub‑words if they exist, otherwise an `<unk>` token is used.  

## Why it matters in interviews  
Interviewers probe your understanding of how sub‑word tokenisers influence model capacity, training speed and robustness to OOVs. They may ask you to compare BPE and SentencePiece on multilingual data or to design a tokeniser that balances vocab size and tokenisation error. Demonstrating knowledge of the trade‑offs in sub‑word granularity shows you can optimise LLM pipelines for both performance and resource constraints.  

## Related terms  
- **Byte‑Pair Encoding (BPE)** – merges frequent symbol pairs to build a sub‑word vocab.  
- **WordPiece** – BPE variant with word boundary markers and likelihood‑based merge optimisation.  
- **SentencePiece** – learns a unigram sub‑word model over raw bytes, producing a language‑model‑based vocab.  
- **Out‑of‑Vocabulary (OOV)** – words not present in the tokeniser’s vocab, handled by sub‑word decomposition or `<unk>`.  
- **Vocabulary Size** – number of distinct tokens a model can recognise; larger vocab reduces sub‑word splits but increases memory.  
- **Tokenisation Error** – mismatch between intended linguistic units and tokeniser output, affecting downstream tasks.  

## Frequently asked questions  
### What is the difference between BPE and WordPiece?  
Both merge frequent symbol pairs, but WordPiece adds a word‑boundary marker and optimises merges using a likelihood criterion, leading to slightly better handling of word boundaries.  

### How does SentencePiece handle multilingual data?  
SentencePiece treats all languages as raw bytes, so it can learn a shared sub‑word vocab across scripts without language‑specific preprocessing, making it suitable for multilingual LLMs.  

### Why is vocabulary size important for LLMs?  
A larger vocab reduces the number of tokens per sentence, lowering sequence length and memory usage, but increases the embedding matrix size and can hurt generalisation if too many rare tokens are included.
