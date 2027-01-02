---
title: Tokenisation Strategies for Multilingual Models
description: Learn interview questions on subword, WordPiece, and character tokenisers for multilingual LLMs, with model answers, follow‑ups and red‑flags.
track: llm-genai
updated: 2026-12-26
review: flagged
---
Multilingual tokenisation is a common topic for LLM, generative‑AI, and data‑science roles. Junior candidates may be asked basic definitions, while senior engineers are expected to design and debug tokeniser pipelines for cross‑lingual models. Use this page to rehearse answers, spot gaps, and prepare follow‑up discussions.

## What interviewers are looking for
- Clear definition of subword, WordPiece and character‑level tokenisation.  
- Understanding of vocabulary size trade‑offs and impact on model‑size, OOV rate and training efficiency.  
- Ability to compare tokeniser behaviour on languages with different morphology (e.g., agglutinative vs isolating).  
- Experience diagnosing tokenisation‑related bugs such as mis‑aligned offsets or excessive fragmentation.  
- Design thinking for building a shared multilingual vocabulary or language‑specific adapters.  

## Interview questions and answers

### 1. What is a subword tokeniser and why is it useful for multilingual models?
A subword tokeniser splits words into pieces that appear frequently across the training corpus, typically using algorithms like BPE or Unigram. It reduces the out‑of‑vocabulary (OOV) problem because rare words can be composed from known subwords, while keeping the vocabulary size manageable (often 30‑60 k tokens). In multilingual settings the same subword may appear in several scripts, allowing parameter sharing and smoother transfer between languages.  
**Follow-up:** How does the choice of merge operations in BPE affect token length distribution?

### 2. How does WordPiece differ from generic BPE?
WordPiece also builds a vocabulary by iteratively merging the most frequent token pairs, but it maximises the likelihood of the training data under a language model rather than raw frequency. Consequently WordPiece tends to produce slightly longer tokens for high‑frequency words and shorter pieces for rare words, which can improve perplexity on downstream tasks. The algorithm is deterministic given the same corpus and vocab size.  
**Follow-up:** When would you prefer BPE over WordPiece in practice?

### 3. Explain the main advantage and disadvantage of character‑level tokenisation.
Character tokenisation treats each Unicode code point as a token, guaranteeing zero OOV rate and perfect alignment with the original text. This is advantageous for languages with large character sets (e.g., Chinese) or for tasks requiring fine‑grained control such as spelling correction. The downside is a dramatically longer sequence length, which inflates memory usage and slows attention computation, often hurting perplexity because the model must learn longer‑range dependencies.  
**Follow-up:** How would you mitigate the sequence‑length issue for character models?

### 4. A multilingual model trained with a 50 k BPE vocab shows high perplexity on Finnish but low on English. What could be causing this?
Finnish is highly agglutinative; a 50 k BPE vocab built primarily on English data will not contain enough subwords to represent Finnish morphemes, leading to excessive fragmentation and longer token sequences. The model therefore sees many rare subwords, increasing perplexity. A remedy is to rebuild the vocabulary on a balanced multilingual corpus or to use language‑specific vocabularies with a shared embedding space.  
**Follow-up:** How would you measure the fragmentation rate across languages?

### 5. Describe how you would debug a tokeniser that mis‑aligns offsets after preprocessing (e.g., lower‑casing and accent stripping).
First, reproduce the issue on a minimal example and print the original string, the pre‑processed string, and the token list with start/end offsets. Verify whether the preprocessing step changes character length (e.g., “é” → “e”). If offsets are computed before preprocessing, they become stale. The fix is to apply tokenisation after all normalisation steps or to adjust offsets using a mapping from original to normalized indices. Unit tests covering Unicode normalisation edge cases prevent regressions.  
**Follow-up:** What unit‑test patterns would you add for multilingual scripts?

### 6. Compare the impact of vocabulary size on memory consumption and downstream performance for subword tokenisers.
Memory consumption scales roughly linearly with vocab size because the embedding matrix has shape `vocab_size × d_model`. Doubling vocab size roughly doubles embedding memory. Larger vocabularies reduce average token length, which can lower sequence length and thus attention cost, often improving downstream speed. However, beyond a certain point (≈80 k for most multilingual models) the marginal gain in token length diminishes while over‑parameterising the embedding layer can hurt generalisation and increase training time.  
**Follow-up:** How would you choose an optimal vocab size for a new language pair?

### 7. How does tokenisation affect the calculation of perplexity?
Perplexity is computed on the token level: `perplexity = exp( - (1/N) * Σ_i log p(t_i) )`, where `N` is the number of tokens. A finer tokenisation (more tokens per sentence) yields a larger `N`, which can artificially lower perplexity if the model predicts common short tokens well, even though the underlying word‑level quality may not improve. Therefore, when comparing models with different tokenisers, report both token‑level and word‑level perplexity or normalise by average token length.  
**Follow-up:** Which internal page explains perplexity in detail?  

### 8. Design a tokenisation pipeline for a model that must support English, Arabic, and Hindi with a single shared vocabulary.
Start with a Unicode‑aware normalisation (NFKC) and script‑preserving lower‑casing for Latin script only. Build a mixed‑script BPE vocabulary on a balanced corpus (≈30 % each language) with a target size of 60 k tokens. Include language‑identifying special tokens (e.g., `<en>`, `<ar>`, `<hi>`) to give the model explicit signals. After tokenisation, store both token IDs and original byte offsets to enable downstream alignment. Finally, evaluate OOV and fragmentation rates per language and adjust merge operations if any language exceeds a 5 % fragmentation threshold.  
**Follow-up:** How would you handle right‑to‑left scripts during training?

### 9. Explain how a character‑level tokeniser interacts with the KV cache during inference.
The KV cache stores key and value vectors for each token position. With character‑level tokenisation, the number of positions grows, so the cache size grows proportionally, increasing memory consumption and cache‑lookup latency. Because the cache is indexed by position, longer sequences also increase the chance of cache eviction in limited‑size implementations, potentially degrading throughput. Efficient inference therefore often prefers subword tokenisers to keep cache footprints modest.  
**Follow-up:** Which internal page discusses KV cache?  

### 10. You observe that a multilingual model frequently splits the English word “information” into three subwords, while the same word appears as a single token in a monolingual English model. What does this indicate and how would you address it?
The multilingual vocab likely allocated limited slots to high‑frequency English words to accommodate many other languages, causing “information” to be represented by multiple subwords. This increases sequence length and may hurt performance on English‑heavy tasks. To address it, you can either (a) increase the overall vocab size, (b) create a language‑adaptive tokeniser that adds language‑specific extensions, or (c) fine‑tune the model with a vocabulary‑re‑alignment step that merges frequent English words back into single tokens while preserving multilingual coverage.  
**Follow-up:** What metric would you monitor to confirm the fix helped?  

### 11. How would you evaluate whether a subword tokeniser is biased toward certain scripts?
Compute the proportion of tokens that belong to each Unicode block after tokenising a balanced multilingual test set. Compare these proportions to the expected distribution based on corpus token counts. A significant deviation (e.g., Latin scripts occupying >70 % of tokens while only representing 40 % of the corpus) indicates bias. Additionally, measure downstream task performance per language; large gaps may stem from tokeniser bias. Mitigation strategies include re‑balancing the training corpus or using script‑aware merging heuristics.  
**Follow-up:** Which page covers bias mitigation strategies?  

### 12. Senior design: Propose a hybrid tokenisation scheme that combines subword and character tokens to handle rare scripts without exploding sequence length.
Use a primary BPE vocabulary for all scripts with a moderate size (≈50 k). For any token that falls below a frequency threshold (e.g., <5 occurrences), fall back to a character‑level encoder that maps each Unicode code point to a small embedding and concatenates them with the subword embedding via a gating network. During training, the model learns to attend to the appropriate representation. This hybrid approach keeps common words short while preserving full coverage for rare scripts, and it adds only a modest increase in parameters because the character encoder can share weights across scripts.  
**Follow-up:** How would you modify the loss to encourage the model to prefer subword tokens when possible?  

### 13. Debugging: A downstream NER system reports mis‑aligned entity spans after using a WordPiece tokenizer. What steps do you take?
1. Verify that the tokenizer’s `return_offsets_mapping` aligns with the original raw text.  
2. Check whether the NER model was trained on tokenised inputs that preserved offsets; if not, re‑train with offset‑aware labels.  
3. Ensure that any post‑processing (e.g., stripping “##” prefixes) does not shift indices.  
4. If the tokenizer uses a different vocab than the training phase, re‑tokenise the training data to maintain consistency.  
5. Add unit tests that feed sentences with multi‑token words and compare predicted spans to ground truth.  
**Follow-up:** Which internal page explains token‑level vs sentence‑level embeddings?  

### 14. Compare the trade‑offs between using a shared multilingual tokenizer versus language‑specific tokenizers when fine‑tuning a large LLM.
A shared tokenizer simplifies model architecture, enables parameter sharing, and reduces the total embedding size, which is beneficial for scaling. However, it may increase fragmentation for low‑resource languages and cause vocabulary competition, lowering per‑language performance. Language‑specific tokenizers can achieve lower OOV rates and shorter sequences, improving downstream accuracy, but they require separate embedding tables or projection layers, increasing memory and complicating multi‑language inference pipelines. The choice depends on deployment constraints (single‑model serving vs per‑language services) and the performance gap measured on validation sets.  
**Follow‑up:** How would you quantify the performance gap efficiently?  

### 15. Advanced: How does tokenisation interact with parameter‑efficient fine‑tuning techniques such as LoRA or prefix‑tuning?
Parameter‑efficient methods modify only a small set of weights (e.g., low‑rank adapters) while keeping the embedding matrix frozen. If the tokenizer changes (e.g., adding new tokens) after fine‑tuning, the new embeddings are untrained, causing a mismatch with the frozen adapters and potentially degrading performance. Therefore, when extending the vocabulary, one must either (a) re‑initialize adapters with the new embedding dimension, (b) fine‑tune the new embeddings briefly, or (c) keep the tokenizer fixed throughout the lifecycle of LoRA‑based models.  
**Follow‑up:** Which page discusses parameter‑efficient fine‑tuning techniques?  

## Red flags in answers
- Claiming that character tokenisation always outperforms subword tokenisation; ignores sequence‑length cost.  
- Stating that a larger vocabulary is universally better; fails to mention diminishing returns and memory impact.  
- Confusing token‑level perplexity with word‑level quality without noting normalization.  
- Suggesting to rebuild the tokenizer for every new language without considering shared embeddings or transfer benefits.  
- Ignoring Unicode normalisation issues, especially for scripts with combining marks.  
- Providing vague numbers (“a lot”, “very high”) instead of concrete ranges (e.g., OOV < 2 %).  
- Overlooking the KV cache impact on inference speed when discussing token length.
