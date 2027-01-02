---
title: Data‑centric AI: Curating Training Corpora for LLMs
description: Learn interview‑ready concepts, strategies, and design patterns for curating, cleaning, and balancing LLM training corpora, with model answers and red‑flag...
track: llm-genai
updated: 2026-12-26
review: passed
---
Data‑centric AI questions appear for LLM engineers, ML research scientists, and senior data‑science leads. Junior roles may face basic sampling and cleaning queries, while senior candidates are probed on pipeline design, bias mitigation, and scaling trade‑offs. Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls.  

## What interviewers are looking for  

- Understanding of why data quality dominates LLM performance.  
- Ability to articulate concrete sampling, deduplication, and filtering techniques.  
- Knowledge of bias, toxicity, and distribution‑shift mitigation strategies.  
- Experience building reproducible data pipelines that scale to billions of tokens.  
- Insight into trade‑offs between corpus size, diversity, and compute budget.  

## Interview questions and answers  

### 1. Why is a data‑centric approach critical for large language models?  

A data‑centric approach recognises that model capacity now far exceeds the information content of most corpora; improvements come from reducing noise, increasing coverage of target domains, and aligning the distribution with downstream tasks. Cleaner, balanced data lowers perplexity, improves calibration, and reduces harmful outputs, making downstream fine‑tuning more efficient.  

**Follow‑up:** How does corpus quality affect downstream few‑shot performance?  

### 2. What are the main steps in a typical LLM data‑curation pipeline?  

1. Source identification (web crawl, books, code, domain‑specific logs).  
2. Language detection and script filtering.  
3. Deduplication at the document and n‑gram level.  
4. Toxicity, profanity, and PII removal using classifiers or regex.  
5. Quality scoring (perplexity, readability, domain relevance).  
6. Stratified sampling to meet target token distribution.  
7. Sharding and metadata tagging for efficient streaming.  

**Follow‑up:** Which step usually consumes the most compute and why?  

### 3. How would you detect and remove near‑duplicate text at scale?  

Compute a MinHash signature for each document, then use locality‑sensitive hashing (LSH) to bucket similar signatures. Within each bucket, calculate Jaccard similarity on shingle sets; discard any pair exceeding a threshold (e.g., 0.9). This reduces both exact and near duplicates without full pairwise comparison, scaling roughly O(N log N).  

**Follow‑up:** What are the trade‑offs of using a higher Jaccard threshold?  

### 4. Explain how you would assess the domain coverage of a candidate corpus.  

Sample a held‑out set of downstream tasks, embed each document with a sentence‑level encoder (e.g., SBERT), and compute cosine similarity between task prompts and corpus embeddings. Plot the similarity distribution; low‑density tails indicate under‑represented domains. Complement this with token‑frequency analysis for domain‑specific vocabularies.  

**Follow‑up:** How could you use this analysis to guide additional data collection?  

### 5. What metrics, besides size, indicate corpus quality for LLM pre‑training?  

- Average per‑token perplexity against a small baseline model (lower is better).  
- Toxicity rate measured by a classifier (e.g., Perspective API).  
- Language‑identification accuracy to ensure intended language mix.  
- Token‑type diversity (ratio of unique tokens to total tokens).  
- Distribution alignment with downstream evaluation sets, often expressed as KL divergence.  

**Follow‑up:** How does high token‑type diversity impact model memorisation?  

### 6. Describe a strategy to balance a multilingual corpus while preserving low‑resource language representation.  

First, compute token counts per language. Define a target proportion (e.g., 5 % for each low‑resource language). Oversample low‑resource data using up‑sampling or synthetic augmentation (back‑translation). Undersample high‑resource languages to meet a global token budget, ensuring the total token count stays within compute limits. Apply language‑aware deduplication to avoid discarding rare scripts.  

**Follow‑up:** What are the risks of aggressive oversampling?  

### 7. How would you mitigate the introduction of harmful bias during data collection?  

- Use a bias‑audit checklist to flag protected attributes.  
- Apply attribute‑balanced sampling: for each demographic slice, enforce a minimum token quota.  
- Run a pre‑filter with a bias detection model (e.g., gender‑bias classifier) and discard high‑bias samples.  
- Document provenance and retain a “bias‑audit log” for reproducibility.  
- After training, evaluate with [LLM bias mitigation strategies](/library/concepts/llm-bias-mitigation-strategies/) to verify impact.  

**Follow‑up:** How would you validate that your mitigation did not overly prune useful content?  

### 8. A model trained on your corpus shows high perplexity on a legal‑document benchmark. What debugging steps do you take?  

1. Verify that legal text is present in the corpus (search token‑frequency for domain‑specific terms).  
2. Check for deduplication that may have removed most legal passages.  
3. Examine the tokenisation scheme; legal jargon may be split into rare sub‑tokens.  
4. Re‑sample or augment the corpus with additional legal documents, preserving the overall token budget.  
5. Retrain a small‑scale model to confirm the fix before full‑scale training.  

**Follow‑up:** Which step would you prioritize if compute budget is limited?  

### 9. Design a reproducible pipeline that can ingest petabytes of raw web data and output a balanced, token‑level sharded dataset for a 175 B‑parameter model.  

- Use a distributed file system (e.g., S3) with a metadata catalog (Glue).  
- Spark jobs for language detection, deduplication (MinHash + LSH), and toxicity filtering.  
- Store intermediate results as Parquet with columns: `doc_id`, `tokens`, `lang`, `quality_score`.  
- Apply a stratified sampler that respects language, domain, and quality buckets, writing final shards as compressed `zstd` files of ~10 GB each.  
- Log all random seeds and sampling ratios in a version‑controlled config (YAML).  
- Validate shard integrity with checksum manifests and a downstream sanity‑check script that computes corpus‑level perplexity on a small baseline model.  

**Follow‑up:** How would you incorporate incremental updates without re‑processing the entire corpus?  

### 10. Compare the trade‑offs between expanding the corpus versus increasing model parameters, referencing scaling laws.  

According to [LLM scaling laws](/library/concepts/llm-scaling-laws/), loss improves roughly as `N^{-0.07}` with model size `N` and as `D^{-0.095}` with dataset size `D`. Hence, adding data yields slightly larger marginal gains than comparable parameter growth, especially once the model reaches the “data‑limited” regime. However, larger models can better exploit high‑quality data, so the optimal strategy is to first reach a data‑sufficient point, then scale parameters.  

**Follow‑up:** At what point does a model become “compute‑bound” rather than “data‑bound”?  

### 11. How would you evaluate the impact of a new cleaning rule (e.g., removing all URLs) on downstream generation quality?  

Run an A/B experiment: train two identical models, one with the rule applied and one without, keeping all other variables constant. Use a suite of automatic metrics—perplexity, BLEU on held‑out prompts, and toxicity scores. Complement with human evaluation for fluency and factuality. Perform statistical significance testing (e.g., paired bootstrap) to confirm differences.  

**Follow‑up:** What metric would you prioritize if the target application is code generation?  

### 12. Explain how you would use a knowledge‑graph to enrich a training corpus for factual accuracy.  

Extract entity mentions from raw text, link them to KG identifiers, and inject structured triples as inline annotations or separate “fact” documents. During training, mask the entity token and ask the model to predict the KG relation, encouraging the model to internalise factual connections. This approach aligns with retrieval‑augmented generation but integrates facts directly into the pre‑training data.  

**Follow‑up:** How does this differ from the approach described in [RAG interview questions and answers](/library/interview-questions/rag-interview-questions/)?  

### 13. What are the privacy considerations when curating user‑generated content, and how can differential privacy be applied?  

User‑generated text may contain PII. Apply automated redaction (named‑entity recognition) and retain only hashed identifiers. To provide formal guarantees, add calibrated noise to token‑frequency histograms before sampling, following the Laplace mechanism with a privacy budget ε. This ensures that the inclusion or exclusion of any single user’s data has limited impact on the final corpus distribution.  

**Follow‑up:** How would you balance ε against the need for high‑quality rare‑domain data?  

### 14. Senior design: Propose a cost‑effective method to keep a production LLM up‑to‑date with emerging terminology without full re‑training.  

Implement continual pre‑training on a streaming “delta” corpus that captures recent web snapshots, filtered for novelty using a change‑detection model (e.g., comparing token‑frequency vectors over time). Use parameter‑efficient fine‑tuning techniques such as LoRA to adapt the model with a small learning‑rate budget, then periodically merge the LoRA weights into the base model. This yields fresh vocabulary coverage while avoiding the expense of training from scratch.  

**Follow‑up:** What risks does continual pre‑training pose to model stability?  

### 15. Debugging: After adding a new multilingual source, you notice a spike in tokenisation errors for Arabic script. How do you resolve it?  

1. Verify that the tokenizer’s vocabulary includes Arabic sub‑word units; if not, extend the BPE merges with a small Arabic‑only corpus.  
2. Re‑run language detection to ensure the source is correctly labelled as Arabic; mis‑labelled data may have been processed with a different tokenizer.  
3. Check for Unicode normalization issues (NFKC vs NFKD) that split ligatures.  
4. Regenerate the tokenised shards for the affected files only, then re‑evaluate perplexity on an Arabic validation set.  

**Follow‑up:** Would you consider a separate tokenizer per language family?  

## Red flags in answers  

- Claiming “more data is always better” without referencing scaling‑law trade‑offs.  
- Vague statements like “we just filter toxic content” without describing concrete models or thresholds.  
- Ignoring deduplication or assuming it is unnecessary for large corpora.  
- Over‑emphasising size while neglecting bias, privacy, or domain coverage.  
- Suggesting full re‑training for minor vocabulary updates, showing lack of parameter‑efficient strategies.  
- Providing inaccurate metrics (e.g., citing “accuracy” for language modelling instead of perplexity).  
- Failing to mention reproducibility tools (seed control, versioned configs).  
- Dismissing multilingual challenges or assuming a single tokenizer works for all scripts.
