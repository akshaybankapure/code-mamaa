---
title: Token‑level vs sentence‑level embeddings
description: Learn the difference between token‑level contextual embeddings from Transformers and sentence‑piece embeddings, their dimensions, similarity uses, and when...
track: llm-genai
updated: 2026-12-16
review: flagged
---
What it is and why it matters: token‑level embeddings are dynamic vectors produced by a Transformer for each input token, while sentence‑piece embeddings are static vectors assigned to sub‑word units by a separate embedding matrix. Understanding the contrast is essential for designing retrieval, similarity search, and downstream fine‑tuning pipelines that balance precision, latency, and memory.  

## Intuition  

A Transformer treats a sentence as a sequence of tokens, computes a contextual representation for each position, and lets later layers mix information across the whole context. The resulting vectors change with surrounding words, so the same token can have many meanings.  

Sentence‑piece models (e.g., BPE, Unigram) first break text into a fixed vocabulary of sub‑words. Each sub‑word has a single, learned embedding that never changes after pre‑training. When you look up “un‑” or “##ing”, you always get the same vector regardless of sentence.  

Think of token‑level embeddings as **context‑aware colours** that adapt to the lighting of the room, whereas sentence‑piece embeddings are **fixed paint swatches**. The former capture nuance (polysemy, syntax), the latter are cheap to store and fast to compare.  

## How it works  

1. **Tokenisation** – Input text is split into tokens using a tokenizer that matches the model’s vocabulary (e.g., WordPiece for BERT, SentencePiece for T5).  
2. **Embedding lookup** – For each token id *t*, the model retrieves a static vector *E[t]* from an embedding matrix *E* ∈ ℝ^{V×d}, where *V* is vocab size and *d* is hidden dimension. This is the sentence‑piece embedding.  
3. **Position encoding** – A deterministic vector *P[pos]* is added to *E[t]* to give *x₀ = E[t] + P[pos]*. Position encoding lets the model distinguish order.  
4. **Transformer layers** – Each layer applies multi‑head self‑attention:  

   `attention(q,k,v) = softmax(q·kᵀ / sqrt(d_k)) · v`  

   where *q, k, v* are linear projections of the current hidden states. The output of the final layer for token *i* is *h_i* ∈ ℝ^{d}.  

5. **Contextual embedding extraction** – The vector *h_i* is the token‑level contextual embedding. It depends on every other token because the attention weights incorporate the whole sequence.  

6. **Pooling (optional)** – To obtain a sentence‑level representation from token‑level embeddings, common strategies are:  

   - **CLS token**: use the hidden state of a dedicated classification token.  
   - **Mean pooling**: `sentence = (1/N) Σ_i h_i`.  
   - **Max pooling**: `sentence = max_i h_i` (element‑wise).  

7. **Similarity** – For static sentence‑piece embeddings, cosine similarity is computed directly on *E[t₁]* and *E[t₂]*. For contextual embeddings, you usually compare either the pooled sentence vector or a specific token’s *h_i* after the same pooling step.  

Key formulas (plain text):  

- Embedding lookup: `e_i = E[token_id_i]`  
- Positional addition: `x_i⁰ = e_i + P[i]`  
- Multi‑head attention output for head *h*: `head_h = attention(W_q^h x, W_k^h x, W_v^h x)`  
- Layer output: `x^{l+1} = LayerNorm(x^l + Σ_h head_h)`  

## Worked example  

```python
import torch
from transformers import AutoTokenizer, AutoModel

# Model with static sub‑word embeddings (BERT‑base)
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased", output_hidden_states=True)

sentence = "The bank will not approve the loan."
tokens = tokenizer(sentence, return_tensors="pt")
# tokens['input_ids'] shape: (1, seq_len)
input_ids = tokens["input_ids"]

# 1. Sentence‑piece embeddings (static)
embedding_matrix = model.embeddings.word_embeddings.weight  # V x d
static_vec = embedding_matrix[input_ids[0, 3]]  # token "bank"
print("Static vector norm:", static_vec.norm().item())

# 2. Contextual embeddings (last hidden state)
with torch.no_grad():
    outputs = model(**tokens)
last_hidden = outputs.last_hidden_state  # (1, seq_len, d)

# Token‑level contextual vector for "bank"
bank_idx = (input_ids == tokenizer.convert_tokens_to_ids("bank")).nonzero(as_tuple=True)[1]
bank_ctx = last_hidden[0, bank_idx, :]  # shape (1, d)
print("Contextual vector norm:", bank_ctx.norm().item())

# 3. Sentence pooling (mean)
sentence_vec = last_hidden.mean(dim=1)  # (1, d)
print("Sentence vector norm:", sentence_vec.norm().item())
```

The static vector for “bank” is identical regardless of the surrounding words. The contextual vector changes because the attention mechanism incorporates “approve”, “loan”, etc. In practice, the cosine similarity between two contextual “bank” vectors from different sentences will differ, while the static similarity stays constant.  

## When to use it and trade‑offs  

| Aspect | Token‑level contextual embeddings | Sentence‑piece (static) embeddings |
|--------|-----------------------------------|-------------------------------------|
| **Memory** | Requires storing full hidden states per token (O(N·d)) | Only the embedding matrix (V·d) is needed |
| **Computation** | Involves full forward pass through all Transformer layers (costly) | Simple lookup, O(1) per token |
| **Semantic nuance** | Captures polysemy, syntax, discourse | Ignores context; good for morphological similarity |
| **Similarity tasks** | Fine‑grained token‑to‑token or sentence‑level matching | Fast approximate nearest‑neighbor search, clustering |
| **Latency** | Higher, especially for long sequences | Near‑instant, suitable for indexing billions of tokens |
| **Use cases** | Retrieval‑augmented generation where query‑document alignment matters, cross‑sentence entailment, probing tasks | Large‑scale lexical search, token‑level clustering, multilingual vocab sharing |

Choose contextual embeddings when you need precise meaning (e.g., RAG pipelines, see [/library/interview-questions/rag-interview-questions/](/library/interview-questions/rag-interview-questions/)). Choose static sentence‑piece embeddings for high‑throughput indexing or when memory is the bottleneck.  

## Common mistakes  

* **Treating static embeddings as contextual** – Using only the lookup vectors for downstream tasks that require sense disambiguation leads to poor performance.  
* **Pooling without masking** – Including padding tokens in mean pooling skews the sentence vector; always mask them out.  
* **Assuming dimensionality is interchangeable** – Different models may use 768, 1024, or 4096 dimensions; mixing vectors without projection introduces scale errors.  
* **Neglecting position encoding** – Dropping the positional addition when extracting token vectors removes order information, which can break downstream similarity that relies on syntax.  
* **Comparing vectors from different layers** – Hidden states evolve; cosine similarity across layers is not comparable unless you explicitly align them.  

## How interviewers test this  

* **Typical question**: “Explain the difference between token‑level contextual embeddings and sentence‑piece embeddings. When would you prefer one over the other?”  
  *Strong answer*: defines both, mentions dynamic vs static nature, cites memory/computation trade‑offs, gives concrete use‑case (e.g., RAG vs lexical search).  
* **Follow‑up**: “How would you obtain a sentence representation from a BERT model?” – Expect mention of CLS token, mean/max pooling, and masking.  
* **Scenario**: “Your retrieval system must index 100 M documents and answer queries in < 50 ms. Which embedding strategy do you pick and why?” – Look for discussion of static embeddings, ANN index, and the latency constraint.  
* **Depth probe**: “What effect does the position encoding have on token‑level embeddings, and can you drop it for similarity tasks?” – Expect explanation that position encoding influences the contextual vector but may be ignored when only lexical similarity is needed, with caveats.  

## Frequently asked questions  

### How do token‑level embeddings handle polysemy?  
Because each token’s vector is computed after self‑attention, the representation incorporates surrounding words, allowing the same surface form (e.g., “bank”) to have distinct vectors in “river bank” vs “financial bank”.  

### Are sentence‑piece embeddings truly static after pre‑training?  
Yes, the embedding matrix is frozen unless you fine‑tune the whole model. Fine‑tuning updates the static vectors, but the term “sentence‑piece embedding” usually refers to the pre‑trained lookup.  

### Can I mix static and contextual embeddings in the same pipeline?  
You can, for example by using static vectors for fast candidate retrieval and then re‑ranking with contextual embeddings. This two‑stage approach balances latency and accuracy.  

### Does pooling affect the dimensionality of the final sentence vector?  
No. Pooling (mean, max, CLS) aggregates across the sequence dimension but retains the hidden size *d*. The resulting sentence vector remains *d*‑dimensional.  

### How does the choice of tokenizer influence the embeddings?  
Tokenisation determines which sub‑words receive static vectors and how many tokens a word splits into. A finer granularity (more sub‑words) yields more lookups but may reduce the ability of the model to learn high‑level semantics directly.  

---  

*Relevant links*:  
- [/library/concepts/tokenisation-strategies-in-llms/](/library/concepts/tokenisation-strategies-in-llms/) – background on sub‑word vocabularies.  
- [/library/interview-questions/rag-interview-questions/](/library/interview-questions/rag-interview-questions/) – retrieval use‑case where contextual embeddings shine.  
- [/library/concepts/kv-cache/](/library/concepts/kv-cache/) – optimisation that speeds up repeated contextual embedding extraction.
