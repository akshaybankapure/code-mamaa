---
title: RAG interview questions and answers
description: Master RAG interview questions covering chunking, embeddings, reranking, and evaluation. Learn to debug retrieval failures and design robust LLM pipelines for senior roles.
track: llm-genai
updated: 2026-12-08
review: passed
---
Retrieval-Augmented Generation (RAG) is a standard topic for LLM Engineer, AI Engineer, and Senior Data Scientist interviews. Interviewers probe your understanding of the full pipeline, from data ingestion and vector search to prompt construction and failure analysis. Use this bank to practice explaining trade-offs in chunking strategies, debugging low-relevance retrieval, and designing systems that balance latency against accuracy in production.

## What interviewers are looking for

- **Pipeline Ownership:** Can you describe the end-to-end flow, including data preprocessing, embedding generation, vector storage, and LLM prompting?
- **Trade-off Analysis:** Do you understand the tension between chunk size, retrieval recall, and context window limits?
- **Debugging Skills:** Can you diagnose why a RAG system is hallucinating or ignoring retrieved context?
- **Evaluation Rigor:** Do you know how to measure retrieval quality (e.g., MRR, NDCG) and generation quality (e.g., faithfulness)?
- **Production Awareness:** Are you aware of latency budgets, cost implications, and the need for reranking?

## Interview questions and answers

### Why is RAG often preferred over fine-tuning for knowledge-intensive tasks?

RAG is preferred when knowledge changes frequently or is highly specific, as it allows updating the knowledge base without retraining the model. Fine-tuning bakes knowledge into weights, which is expensive to update and can lead to catastrophic forgetting. RAG also provides traceability, as you can cite the source documents for generated answers. For static, stylistic tasks, fine-tuning may be better, but for factual queries over large, evolving corpora, RAG offers better maintainability and lower hallucination rates. See [RAG vs fine-tuning](/library/compare/rag-vs-fine-tuning/) for a deeper comparison.

**Follow-up:** When would you choose fine-tuning over RAG despite these advantages?

### How does chunking strategy affect retrieval quality?

Chunking determines the granularity of information retrieved. Small chunks (e.g., 100 tokens) allow precise matching but may lack context, leading to fragmented answers. Large chunks (e.g., 1,000 tokens) provide more context but dilute the embedding signal, causing the vector to represent a mix of topics. A common approach is to use medium-sized chunks (256-512 tokens) with overlap (10-20%) to preserve boundary context. The optimal size depends on the query type; factual queries benefit from smaller chunks, while summarization tasks require larger ones.

**Follow-up:** How would you handle documents with complex structures like tables or code blocks?

### What is the difference between dense and sparse retrieval?

Dense retrieval uses embeddings to capture semantic similarity, mapping text to a high-dimensional vector space where similar meanings are close. Sparse retrieval (e.g., BM25) relies on term frequency and inverse document frequency, matching exact keywords. Dense retrieval excels at paraphrasing and semantic understanding but can miss rare technical terms. Sparse retrieval is fast and interpretable but struggles with synonyms. Hybrid retrieval combines both, often using reciprocal rank fusion, to leverage the strengths of each method.

**Follow-up:** How do you combine scores from dense and sparse retrieval methods?

### Why is reranking necessary in a RAG pipeline?

Initial retrieval (e.g., top-20 from a vector DB) prioritizes speed, often using approximate nearest neighbor (ANN) algorithms. These results may include irrelevant documents due to embedding noise or semantic drift. Reranking uses a cross-encoder model that processes the query and each document pair jointly, providing a more accurate relevance score. This step is computationally expensive, so it is applied only to the top-k candidates. Reranking significantly improves precision, ensuring the LLM receives the most relevant context, which reduces hallucinations and improves answer quality.

**Follow-up:** What are the latency implications of adding a reranker to the pipeline?

### How do you evaluate the retrieval component of a RAG system?

Retrieval is evaluated using information retrieval metrics. Mean Reciprocal Rank (MRR) measures how high the first relevant document appears in the list. Normalized Discounted Cumulative Gain (NDCG) accounts for multiple relevant documents and their positions. You need a labeled dataset of query-document pairs. If ground truth is unavailable, you can use LLM-as-a-judge to score relevance, though this is less reliable. High retrieval metrics do not guarantee good generation, but poor retrieval almost always leads to poor answers.

**Follow-up:** How do you handle the lack of labeled data for evaluation in early stages?

### What is the "lost in the middle" phenomenon?

LLMs often attend more strongly to the beginning and end of the input context, ignoring information in the middle. In RAG, if relevant facts are buried in the center of a long context window, the model may miss them. This is related to the [attention mechanism](/library/concepts/attention-mechanism/) and positional encoding biases. Mitigation strategies include placing the most relevant chunks at the start or end of the prompt, reducing the number of retrieved chunks, or using a reranker to ensure the top-ranked (most relevant) chunks are positioned strategically.

**Follow-up:** How does this phenomenon change with newer, longer-context models?

### How do you handle hallucinations in RAG outputs?

Hallucinations in RAG often stem from the model ignoring retrieved context or retrieving irrelevant information. To mitigate this, enforce a "grounding" instruction in the prompt, such as "Answer only using the provided context. If the answer is not in the context, say 'I don't know'." You can also implement a post-hoc verification step where a second LLM call checks if the answer is supported by the retrieved chunks. Additionally, improving retrieval quality and using reranking reduces the likelihood of the model being forced to guess.

**Follow-up:** How do you measure the faithfulness of the generated answer?

### What is the role of metadata filtering in RAG?

Metadata filtering allows you to constrain the search space before vector similarity calculation. For example, you can filter by document type, date, or author. This is crucial for precision in large corpora. If a user asks about "2023 sales," you can filter to only 2023 documents, preventing the retrieval of older, irrelevant data. Metadata filtering is typically applied at the database level (e.g., in Pinecone, Weaviate, or pgvector) and is much faster than post-filtering. It also helps in multi-tenant systems by isolating data per user or organization.

**Follow-up:** How do you handle metadata that is not present in all documents?

### How do you optimize the latency of a RAG system?

Latency is dominated by embedding generation, vector search, reranking, and LLM inference. To optimize, use a fast embedding model, cache frequent queries, and use approximate nearest neighbor (ANN) indexes for vector search. Reranking can be skipped for simple queries or applied only to the top-5 candidates. For LLM inference, use streaming responses to improve perceived latency. You can also use a smaller, faster model for initial retrieval and a larger model only if the initial answer is uncertain. Profiling each stage is essential to identify bottlenecks.

**Follow-up:** How do you balance latency against answer quality?

### What are the common failure modes of RAG systems?

Common failures include: 1) Retrieval failure: The correct document is not in the top-k results. 2) Context overflow: Too many chunks are retrieved, exceeding the context window or diluting attention. 3) Prompt injection: Malicious content in retrieved documents manipulates the LLM. 4) Stale data: The knowledge base is not updated, leading to outdated answers. 5) Ambiguous queries: The user's question is too vague for effective retrieval. Debugging requires logging the retrieved chunks, their scores, and the final prompt to isolate the failure point.

**Follow-up:** How do you protect against prompt injection in retrieved content?

### How do you handle multi-hop questions in RAG?

Multi-hop questions require information from multiple documents to form an answer. Standard single-step RAG often fails here. Solutions include: 1) Iterative retrieval: The LLM generates a sub-question, retrieves documents, and repeats until the answer is found. 2) Graph RAG: Using a knowledge graph to traverse relationships between entities. 3) Agentic RAG: An agent plans the retrieval steps, executes them, and synthesizes the result. These approaches are more complex and expensive but necessary for complex reasoning tasks.

**Follow-up:** What are the cost implications of iterative retrieval?

### How do you update the knowledge base in a production RAG system?

Updates require re-embedding new or changed documents and updating the vector index. This can be done incrementally if the vector database supports upserts. You must handle versioning to avoid serving stale data during updates. A common pattern is to maintain two indexes: one for serving and one for updates. Once the update index is ready, you swap the pointers. You also need to handle deletions, which can be tricky in some vector databases. Monitoring the freshness of data is critical for trust.

**Follow-up:** How do you handle large-scale updates without downtime?

### What is the difference between RAG and traditional search engines?

Traditional search engines return a list of links or snippets, leaving the synthesis to the user. RAG synthesizes a direct answer using the retrieved context. Search engines optimize for click-through rate and relevance ranking, while RAG optimizes for answer completeness and faithfulness. RAG requires a generative model and is more computationally expensive. Search engines are better for exploratory queries where the user wants to browse sources, while RAG is better for specific, factual queries where a direct answer is needed.

**Follow-up:** When would you use a traditional search engine instead of RAG?

### How do you handle conflicting information in retrieved documents?

If retrieved documents contain conflicting facts, the LLM may produce a confused or incorrect answer. Mitigation strategies include: 1) Prioritizing sources by authority or recency in the prompt. 2) Using a reranker that considers source reliability. 3) Instructing the LLM to acknowledge the conflict if it detects one. 4) Filtering out low-quality or untrusted sources during ingestion. This is a hard problem, and no perfect solution exists, but transparency about uncertainty is key.

**Follow-up:** How do you define "authority" for different domains?

### How do you monitor the performance of a RAG system in production?

Monitor both retrieval and generation metrics. For retrieval, track the average relevance score of top-k results and the frequency of empty results. For generation, track user feedback (thumbs up/down), latency, and cost per query. Use LLM-as-a-judge on a sample of queries to estimate faithfulness and relevance. Alert on spikes in latency or drops in user satisfaction. A/B test changes to chunking, prompting, or models to measure impact. Logging the full pipeline state is essential for debugging.

**Follow-up:** How do you handle user feedback that is ambiguous?

## Red flags in answers

- **Ignoring retrieval quality:** Focusing only on the LLM prompt while admitting the retrieval step is "just a vector search." This shows a lack of understanding that RAG is only as good as its retrieval.
- **No evaluation strategy:** Claiming you "just look at the answers" without mentioning metrics like MRR, NDCG, or faithfulness. This indicates a lack of engineering rigor.
- **Over-reliance on large chunks:** Suggesting using 4,000-token chunks to "capture more context" without addressing the dilution of embedding signals or the "lost in the middle" problem.
- **Ignoring latency:** Proposing complex multi-step agentic RAG for a simple chatbot without considering the cost and latency implications.
- **No error handling:** Assuming retrieval always returns relevant results and not discussing what happens when the context is empty or irrelevant.
- **Confusing RAG with fine-tuning:** Not understanding that RAG does not change the model weights, or believing that RAG can teach the model new reasoning skills rather than just providing facts.
