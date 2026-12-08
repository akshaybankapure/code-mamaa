---
title: RAG interview questions and answers
description: Learn key RAG interview questions, model answers, and red flags covering chunking, embeddings, retrieval, prompting, evaluation, and production.
track: llm-genai
updated: 2026-12-08
review: passed
---
Retrieval‑augmented generation is a common focus for LLM engineers, data scientists building search‑enhanced chatbots, and senior ML platform roles. Interview depth ranges from basic concepts for junior candidates to system‑design trade‑offs for senior engineers. Use this page to rehearse concise answers, anticipate follow‑ups, and spot gaps in your preparation.

## What interviewers are looking for
- Clear understanding of the end‑to‑end RAG pipeline and why each stage matters.  
- Ability to choose appropriate chunking, embedding, and retrieval strategies for a given data set.  
- Knowledge of prompt engineering techniques that combine retrieved text with LLM inputs.  
- Skills to evaluate RAG outputs (relevance, hallucination, latency) and to debug failure modes.  
- Experience designing production‑ready RAG services, including caching, scaling, and monitoring.

## Interview questions and answers

### 1. What is Retrieval‑Augmented Generation and how does it differ from fine‑tuning a model?
**Answer:** Retrieval‑augmented generation (RAG) combines a frozen LLM with an external knowledge store. At inference time the system first retrieves the most relevant passages, then conditions the LLM on those passages to generate a response. Unlike fine‑tuning, RAG does not modify model weights; it updates knowledge by changing the index, which is cheaper and avoids catastrophic forgetting. The trade‑off is added latency and the need to manage retrieval quality.  
**Follow‑up:** When would you prefer fine‑tuning over RAG?

### 2. Explain the role of chunking in a RAG system and give a rule‑of‑thumb for chunk size.
**Answer:** Chunking splits long documents into manageable pieces that can be embedded and indexed. The chunk size must balance two opposing forces: larger chunks preserve more context but can reduce retrieval precision because each vector covers a broader topic; smaller chunks improve lexical recall but may lose essential context. A common rule‑of‑thumb is **200‑300 tokens** (roughly 100‑150 words, i.e., 2‑4 short sentences for dense technical text) or a token limit that fits comfortably within the LLM’s context window after adding the prompt.  
**Follow‑up:** How would you handle overlapping chunks?

### 3. What embedding model would you choose for a multilingual knowledge base and why?
**Answer:** For multilingual corpora, a multilingual transformer such as `sentence‑transformers/all‑mpnet‑base‑v2` or a dedicated multilingual model like `mBERT` fine‑tuned for sentence embeddings works well. These models map texts from different languages into a shared vector space, enabling cross‑language retrieval without separate indexes. They also provide a good trade‑off between accuracy and inference speed, which is critical for production RAG pipelines.  
**Follow‑up:** How would you evaluate embedding quality across languages?

### 4. Describe the difference between sparse (e.g., BM25) and dense retrieval, and when you would combine them.
**Answer:** Sparse retrieval uses term‑frequency statistics (BM25) and excels when exact keyword matches are important. Dense retrieval relies on neural embeddings, capturing semantic similarity even when vocabularies differ. Combining them—often called hybrid retrieval—leverages BM25’s precision for lexical matches and dense vectors for semantic matches. A typical approach is to retrieve top‑k from each method, then merge and rerank. This is useful when the corpus contains both highly technical jargon and natural language descriptions.  
**Follow‑up:** What are the computational implications of hybrid retrieval?

### 5. How does a reranker improve the quality of retrieved passages?
**Answer:** A reranker takes the initial retrieval set (often 100‑1000 candidates) and scores each passage with a cross‑encoder that jointly encodes the query and passage. Because the model sees both inputs together, it can capture fine‑grained relevance signals that bi‑encoders miss. The reranker then selects the top‑k passages for the LLM, reducing hallucination and improving factual grounding. The trade‑off is higher latency; therefore, rerankers are typically applied only in latency‑tolerant settings or on a small candidate set.  
**Follow‑up:** How would you mitigate the latency introduced by a cross‑encoder reranker?

### 6. Write a short Python snippet that builds a FAISS index from a list of sentence embeddings and performs a similarity search.
```python
import faiss, numpy as np

embeddings = np.load('embeds.npy').astype('float32')   # shape (N, d)
index = faiss.IndexFlatL2(embeddings.shape[1])        # L2 distance
index.add(embeddings)                                 # add N vectors

query = np.load('query.npy').astype('float32')        # shape (1, d)
D, I = index.search(query, k=5)                       # distances, indices
print('Top‑5 ids:', I[0])
```
**Follow‑up:** How would you switch to an IVF‑PQ index for a corpus of 10 M vectors?

### 7. What prompting pattern is commonly used to inject retrieved passages into a LLM, and why?
**Answer:** The “retrieval‑augmented prompt” pattern places a clear separator (e.g., `---`) and a short instruction such as “Use the following excerpts to answer the question.” The retrieved passages are listed after the separator, followed by the user query. This format signals the model to treat the excerpts as grounding material, reducing hallucination. It also respects the LLM’s context limit by allowing the system to truncate or prioritize passages.  
**Follow‑up:** How would you handle cases where the retrieved text exceeds the model’s context window?

### 8. Which evaluation metrics are appropriate for measuring RAG performance beyond perplexity?
**Answer:** Perplexity alone does not capture factual correctness. Common RAG metrics include Retrieval Recall@k, MRR (Mean Reciprocal Rank), and n‑gram overlap scores such as ROUGE‑L. For factual grounding, Exact Match (EM) on answer spans and a hallucination metric like Faithfulness (e.g., using a classifier) are used. Human evaluation remains essential for nuanced judgments. See the [Classification metrics cheat sheet](/library/cheat-sheets/classification-metrics/) for binary‑classification‑style grounding scores.  
**Follow‑up:** How would you set up an A/B test to compare two retrieval pipelines?

### 9. Identify three typical failure modes in a RAG system and a mitigation strategy for each.
**Answer:**  
1. **Irrelevant retrieval** – caused by poor embeddings or chunking. Mitigate by fine‑tuning the encoder on domain data or using hybrid retrieval.  
2. **Hallucination despite relevant passages** – the LLM ignores the context. Use instruction‑style prompts and enforce a “ground‑only” generation mode (e.g., temperature 0, stop tokens).  
3. **Latency spikes** – due to large index scans or reranking. Cache frequent queries, employ approximate nearest‑neighbor indexes, and batch reranker calls. Monitoring KV‑cache usage in the LLM ([KV cache in LLM inference explained](/library/concepts/kv-cache/)) helps diagnose repeated inference overhead.  
**Follow‑up:** How would you detect hallucination automatically at inference time?

### 10. Design a production‑grade RAG service that must serve 500 QPS with a 200 ms SLA. Outline the main components and scaling considerations.
**Answer:** The architecture includes: (1) an API gateway for request throttling; (2) a preprocessing layer that tokenises and chunks incoming queries; (3) a dense‑retrieval service backed by a sharded FAISS IVF‑PQ index, horizontally scaled; (4) an optional BM25 service for hybrid retrieval; (5) a lightweight reranker (e.g., distilled cross‑encoder) running on GPU; (6) a prompt‑assembly module that inserts top‑k passages; (7) an LLM inference server with KV‑cache enabled and batch inference; (8) a monitoring stack tracking latency, recall@k, and hallucination scores. Autoscaling is driven by request latency; hot‑query results are cached for < 5 seconds.  
**Follow‑up:** What observability metrics would you collect to alert on degradation?

### 11. How does the bias‑variance trade‑off manifest in the choice of retrieval model size?
**Answer:** A small encoder (high bias) may under‑fit the semantic structure of the corpus, leading to low recall. A very large encoder (low bias, high variance) can over‑fit to the training data, capturing noise that hurts generalisation to unseen queries and increasing inference cost. Selecting a model size involves balancing retrieval quality against latency and resource usage, analogous to the classic [bias‑variance trade‑off](/library/concepts/bias-variance-tradeoff/).  
**Follow‑up:** How would you empirically find the sweet spot?

### 12. Explain the sliding window pattern and its relevance to chunking long documents for RAG.
**Answer:** The sliding window pattern creates overlapping chunks by moving a fixed‑size window across the text with a stride smaller than the window length. Overlap preserves context that would otherwise be split at chunk boundaries, improving retrieval relevance for queries that span sentence boundaries. Typical settings use a 200‑token window with a 50‑token stride, ensuring each token appears in multiple chunks. See the [Sliding window pattern](/library/dsa-patterns/sliding-window/) for algorithmic details.  
**Follow‑up:** How does overlap affect index size and retrieval speed?

### 13. What are the security considerations when exposing a RAG endpoint that queries proprietary documents?
**Answer:** Risks include data leakage through prompts, query logging, and model outputs that inadvertently expose confidential text. Mitigations: (1) enforce strict access control and audit logs; (2) strip or mask PII before indexing; (3) apply response sanitisation (e.g., regex filters) to block verbatim excerpts beyond a length threshold; (4) use encrypted storage for the index and secure TLS for API traffic. Additionally, monitor for prompt injection attacks where a user tries to manipulate the retrieved context.  
**Follow‑up:** How would you test for prompt injection vulnerabilities?

### 14. Compare the impact of temperature and top‑p sampling on the factuality of RAG‑generated answers.
**Answer:** Higher temperature or larger top‑p values increase randomness, which can improve diversity but also raise the chance of hallucination because the model may deviate from the grounding passages. For factual RAG, low temperature (≈0.0‑0.2) and a moderate top‑p (≈0.8‑0.9) are preferred, forcing the model to follow the retrieved context closely. Empirical studies show a strong correlation between low sampling randomness and higher exact‑match scores on fact‑based benchmarks.  
**Follow‑up:** When might you deliberately increase temperature in a RAG system?

### 15. How would you incorporate user feedback to continuously improve a RAG pipeline?
**Answer:** Collect explicit feedback (thumbs up/down) and implicit signals (click‑through, dwell time). Use relevance feedback to re‑rank or fine‑tune the dense encoder with contrastive loss, updating the index periodically. For hallucination feedback, label erroneous generations and train a classifier to filter future outputs. Close the loop by deploying updated embeddings and prompt templates via canary releases, measuring impact with A/B testing ([A/B testing interview questions and answers](/library/interview-questions/ab-testing-interview-questions/)).  
**Follow‑up:** How do you ensure that online fine‑tuning does not degrade performance on earlier queries?

## Red flags in answers
- Claiming RAG completely eliminates hallucination without qualifying the need for prompt engineering.  
- Ignoring latency and scaling concerns; focusing only on model accuracy.  
- Suggesting to store raw documents in the index without discussing privacy or encryption.  
- Recommending extremely large chunk sizes (e.g., whole documents) which defeat the purpose of retrieval.  
- Mixing up retrieval recall with generation perplexity as a single metric.  
- Overlooking the need for overlapping windows when describing chunking.  
- Stating that any embedding model works for all domains without mentioning domain adaptation.
