---
title: RAG vs fine-tuning
description: Compare Retrieval‑Augmented Generation and fine‑tuning (including LoRA) on cost, freshness, hallucination risk, evaluation, and hybrid strategies for...
track: llm-genai
updated: 2026-12-08
review: passed
---
Retrieval‑Augmented Generation (RAG) injects external knowledge at inference time, while fine‑tuning adjusts the model’s parameters to embed that knowledge. RAG wins when data change rapidly or cost per query must stay low; fine‑tuning wins when you need deterministic behaviour and tight latency budgets.

## At a glance

| Dimension | Retrieval‑Augmented Generation (RAG) | Fine‑tuning / LoRA |
|-----------|--------------------------------------|--------------------|
| **Knowledge freshness** | Immediate – new documents appear in the index without model changes | Delayed – must re‑train or re‑apply LoRA to incorporate updates |
| **Inference latency** | Extra retrieval step (typically 50‑200 ms) plus model forward pass | Single forward pass; lower latency if model fits in memory |
| **Compute cost per query** | Retrieval cost + unchanged model inference (cheap if using vector DB) | Fixed training cost; inference cost unchanged but larger model may be needed |
| **Hallucination propensity** | Lower for retrieved facts (grounded generation) but can still hallucinate when retrieval fails | Higher if model over‑generalises; LoRA can reduce drift but not eliminate hallucination |
| **Evaluation complexity** | Two‑stage metrics: retrieval recall + generation quality (e.g., R‑Precision + BLEU) | Single‑stage generation metrics (perplexity, ROUGE, task‑specific scores) |
| **Scalability** | Scales with document corpus size; vector DB can handle billions of passages | Scaling requires larger models or more parameters; LoRA adds modest overhead |
| **Control granularity** | Fine‑grained: can swap out or filter sources per query | Coarse‑grained: behaviour changes globally across all inputs |
| **Typical use‑case** | FAQ bots, legal/compliance assistants, any domain with rapidly evolving facts | Sentiment‑specific chat, style transfer, domain‑specific jargon where latency is critical |

## What each approach actually does

### Retrieval‑Augmented Generation  
RAG couples a dense vector store (e.g., FAISS, Milvus) with a language model. At query time the system:

1. **Embed the user prompt** with the same encoder used to index documents.  
2. **Perform a nearest‑neighbour search** to fetch *k* relevant passages (often 3‑10).  
3. **Concatenate** the retrieved texts to the prompt (or feed them via a cross‑attention layer).  
4. **Generate** the final answer with the LLM.

Strengths  
* **Freshness** – adding a new document to the index instantly makes it searchable.  
* **Cost efficiency** – the model itself never changes; you can keep a base model frozen and only pay for retrieval compute.  
* **Reduced hallucination** – the model can cite concrete sources, and you can enforce citation checks.

Weaknesses  
* **Retrieval failure** – if the top‑k set misses the needed fact, the model may still hallucinate.  
* **Latency overhead** from the similarity search, especially with large corpora unless you use approximate ANN.  
* **Complex evaluation** – you must measure both retrieval recall and generation quality, which can be contradictory.

### Fine‑tuning (including LoRA)  
Fine‑tuning updates the model’s weights on a domain‑specific dataset. LoRA (Low‑Rank Adaptation) adds trainable rank‑decomposition matrices to existing linear layers, keeping the base model frozen and requiring far fewer parameters (often <1 % of total).

Typical pipeline:

1. **Collect** a high‑quality dataset of input‑output pairs reflecting the target behaviour.  
2. **Train** either full‑parameter or LoRA adapters for a few epochs (often <0.5 % of the original compute).  
3. **Deploy** the adapted model; inference is a single forward pass.

Strengths  
* **Deterministic behaviour** – the model always responds the same way to identical inputs, useful for compliance.  
* **Low latency** – no external retrieval step; the model can be quantised or compiled for speed.  
* **Better style or task alignment** – LoRA can inject nuanced patterns (tone, jargon) that are hard to capture with retrieval alone.

Weaknesses  
* **Staleness** – the model only knows what was present during training; updating requires another fine‑tuning run.  
* **Higher upfront compute** – even LoRA needs GPU hours, especially for large corpora.  
* **Risk of over‑fitting** – if the fine‑tuning set is small, the model may memorize and hallucinate on out‑of‑distribution queries.

## When to choose which

| Scenario | Recommended approach | Rationale |
|----------|----------------------|-----------|
| **Rapidly changing knowledge base (e.g., news, product catalog)** | RAG | Adding a new document to the vector store updates the system instantly; no re‑training needed. |
| **Strict latency budget (<50 ms) for high‑throughput API** | Fine‑tuning (LoRA) | Eliminates the retrieval round‑trip; a frozen model with LoRA adapters fits in GPU memory and runs in a single pass. |
| **Need for verifiable citations** | RAG | Retrieved passages can be displayed alongside the answer, enabling audit trails. |
| **Domain‑specific jargon or style (legal drafting, brand voice)** | Fine‑tuning (LoRA) | Embedding the style in the model yields consistent output without relying on external text that may be noisy. |
| **Limited GPU budget for training** | RAG | No training required; only inference on a base model plus cheap ANN search. |
| **Hybrid requirement: low latency but also occasional up‑to‑date facts** | Combine both | Use a fine‑tuned base model for speed, and fall back to retrieval for queries flagged as “needs fresh data” (e.g., via a classifier). |
| **Regulatory compliance demanding deterministic responses** | Fine‑tuning | A frozen, audited model can be version‑controlled; retrieval pipelines are harder to certify because the external corpus may change. |

### Example decision flow
1. **Is the knowledge static for months?** → Yes → Consider fine‑tuning.  
2. **Do you need citations for every answer?** → Yes → Prefer RAG or hybrid.  
3. **Is per‑query cost a primary constraint?** → Yes → RAG with a small base model.  
4. **Do you have GPU time for a few epochs?** → Yes → LoRA fine‑tuning for style alignment.  

## How to answer this in an interview

> “Retrieval‑Augmented Generation and fine‑tuning solve the same problem—adding knowledge to an LLM—but in opposite directions. RAG keeps the model frozen and injects external facts at inference time, which gives instant freshness and lower training cost, at the expense of extra retrieval latency and a two‑stage evaluation. Fine‑tuning (including LoRA) rewrites the model’s parameters, delivering deterministic, low‑latency responses and tighter control over style, but it requires upfront compute and becomes stale when the underlying data change. In practice I pick RAG for rapidly evolving corpora or when I must show sources, and I pick fine‑tuning when latency, consistency, or brand voice are paramount. A hybrid—fine‑tuned base plus a fallback retrieval layer—covers most production needs.”  

## Frequently asked questions

### How does RAG reduce hallucination compared with a fine‑tuned model?  
When the retrieved passages contain the exact fact, the model can copy or paraphrase them, grounding the output. If retrieval fails, the model still relies on its internal knowledge and may hallucinate, so retrieval quality directly impacts hallucination rate.

### Can LoRA be applied on top of a RAG‑enabled model?  
Yes. You can fine‑tune the generator with LoRA to improve style or task alignment while still feeding retrieved documents. The two mechanisms are orthogonal: LoRA adapts the model’s internal weights; RAG supplies external context.

### What metrics should I use to evaluate a RAG system?  
Measure *retrieval recall* (e.g., R‑Precision@k) to ensure relevant documents are fetched, then assess generation quality with BLEU/ROUGE or task‑specific scores. Combining them into a weighted metric (e.g., Retrieval‑augmented F1) gives a single figure of merit.

### How often should I re‑index the vector store for a live knowledge base?  
Re‑index whenever new documents cross a relevance threshold. In practice, a nightly batch or an incremental update pipeline (e.g., using streaming embeddings) keeps freshness within a few hours without full re‑build.

### Does fine‑tuning increase the model’s perplexity on the original pre‑training distribution?  
Typically yes; adapting parameters shifts the distribution toward the fine‑tuning data, raising perplexity on generic text. LoRA mitigates this because the base model stays frozen, preserving original language modelling ability.

### Is it cheaper to run a large base model with RAG or a smaller fine‑tuned model?  
Running a large frozen model plus retrieval can be cheaper per query if you already have the vector store infrastructure, because the inference cost scales with model size. A smaller fine‑tuned model reduces compute per token but may require additional engineering to maintain knowledge freshness. The optimal choice depends on your query volume and latency budget.
