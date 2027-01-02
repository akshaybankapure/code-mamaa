---
title: Prompt Engineering for Few‑Shot Retrieval
description: Learn how to design few‑shot prompts for retrieval‑augmented LLMs, covering intuition, mechanics, templates, evaluation, trade‑offs and interview tips.
track: ml-system-design
updated: 2026-12-17
review: passed
---
What is few‑shot retrieval prompting and why does it matter?  
It is the practice of writing concise example‑rich prompts that steer a large language model (LLM) to query an external knowledge store and incorporate the retrieved passages into its answer. Effective prompts dramatically improve factual accuracy and reduce hallucination without fine‑tuning, making them essential for production‑grade RAG systems.

## Intuition

Retrieval‑augmented generation (RAG) splits a task into two stages: (1) a dense or sparse retriever selects a handful of documents that are likely to contain the answer, and (2) the LLM consumes those documents together with the user query to produce a response. In few‑shot prompting we give the model a few exemplars that illustrate the desired **input‑retrieval‑output** pattern. The model learns, from the examples, how to format the retrieval request, how to cite passages, and how to blend evidence with reasoning. The key intuition is that LLMs are strong pattern‑matchers; a well‑chosen few‑shot template provides the pattern they need to treat the retrieved text as a first‑class argument rather than as raw background.

## How it works

1. **Select a retriever** – typically a bi‑encoder that maps query `q` and document `d` to vectors `v_q`, `v_d`. Similarity is computed with dot product or cosine: `score(q,d) = v_q · v_d`. Top‑k documents are returned.  
2. **Create a prompt template** – a string with placeholders for the user query, retrieved passages, and optional instructions. A common skeleton is:

   ```text
   [Instruction]
   Question: {query}
   Retrieved:
   {passage_1}
   {passage_2}
   ...
   Answer:
   ```

3. **Populate few‑shot examples** – for each example we run the retriever on a known question, record the top‑k passages, and write the expected answer that cites those passages. The example block looks like:

   ```text
   Question: Who invented the telephone?
   Retrieved:
   1. "Alexander Graham Bell filed a patent in 1876..."
   2. "The first successful voice transmission was by Bell..."
   Answer: Alexander Graham Bell invented the telephone, as shown in passages 1 and 2.
   ```

4. **Insert the current query** – after the examples, append the new query and a placeholder for its retrieved passages. The LLM receives the full prompt in a single forward pass.

5. **Post‑processing** – optionally parse the model’s answer to extract citations, verify that cited passages actually contain the claimed facts, and fallback to a “no‑answer” response if confidence is low.

**Key formulas**

- Retrieval score (cosine similarity):  

  `score(q,d) = (v_q / ||v_q||) · (v_d / ||v_d||)`  

- Passage concatenation length constraint:  

  `len(prompt) ≤ L_max`.  
  If `L_max` is 8192 tokens, enforce  

  `sum_i len(passage_i) ≤ L_max - len(examples) - len(query) - overhead`.  

- Confidence estimation (optional): a common heuristic is to use the softmax probability of the generated answer token, optionally combined with a separate classifier. For example:  

  `conf = softmax(logits)[answer_token]`  

  (Any combination with retrieval similarity scores is ad‑hoc and should be validated empirically.)

## Worked example

Suppose we have a corpus of 1 M short paragraphs and a bi‑encoder that produces 768‑dim vectors. We want the top‑2 passages for the query *“What is the capital of Iceland?”*.

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# mock vectors (in practice obtained from a trained bi‑encoder)
v_q = np.random.randn(1, 768)                     # query embedding
doc_embeddings = np.random.randn(1_000_000, 768)  # corpus embeddings

# compute cosine similarity efficiently with matrix multiplication
sims = cosine_similarity(v_q, doc_embeddings)[0]

# indices of the two highest scores (unsorted)
top_k = np.argpartition(-sims, 2)[:2]

# placeholder corpus – in real code this would be a list of the actual documents
corpus = ["Document 0 text …", "Document 1 text …", "..."]  # etc.

top_passages = [corpus[i] for i in top_k]
print(top_passages)
```

Assume the retrieved passages are:

1. “Reykjavík is the capital and largest city of Iceland, located on the southwestern coast.”
2. “The city of Reykjavík hosts the Icelandic parliament and most governmental ministries.”

Prompt template (few‑shot examples omitted for brevity):

```text
Answer the following question using only the retrieved passages. Cite each passage with its number.

Question: What is the capital of Iceland?
Retrieved:
1. Reykjavík is the capital and largest city of Iceland, located on the southwestern coast.
2. The city of Reykjavík hosts the Icelandic parliament and most governmental ministries.
Answer:
```

When sent to a 13B LLM, the model returns:

```text
Reykjavík is the capital of Iceland (see passage 1). It also houses the parliament (see passage 2).
```

The answer can be programmatically verified by checking that the word “Reykjavík” appears in passage 1.

## When to use it and trade‑offs

| Situation | Benefit of few‑shot RAG prompting | Primary trade‑off |
|-----------|-----------------------------------|-------------------|
| High factual accuracy required (e.g., legal or medical QA) | Explicit citations reduce hallucination | Longer prompts increase latency and token cost |
| Limited compute for fine‑tuning | No additional training; works with frozen LLM | Retrieval quality dominates performance |
| Dynamic knowledge base (e.g., news) | Updating the index instantly reflects in answers | Retriever must be kept up‑to‑date; stale embeddings cause errors |
| Multi‑turn conversation | Few‑shot examples can embed dialogue context | Prompt length grows quickly with turn history |
| Low‑resource languages | Few‑shot examples can teach language‑specific formatting | Scarcity of high‑quality retrieved documents limits gains |

## Common mistakes

* **Over‑loading the prompt** – inserting too many passages or examples exceeds the model’s context window, causing truncation of critical information.  
* **Mismatched citation style** – failing to instruct the model how to reference passages leads to untraceable answers.  
* **Using a generic retriever** – a dense retriever trained on unrelated domains yields irrelevant passages, nullifying the few‑shot benefit.  
* **Neglecting token budgeting** – forgetting that each example consumes tokens, so the final query may be forced into the “no‑answer” fallback.  
* **Assuming the LLM will verify facts** – the model does not perform logical checks; verification must be done downstream.

## How interviewers test this

* **Prompt design question** – “Design a prompt that makes a retrieval‑augmented LLM cite its sources.” A strong answer outlines a template, explains the role of few‑shot examples, and mentions token budgeting.  
* **Evaluation metrics** – “How would you measure the quality of your few‑shot RAG system?” Expect discussion of citation precision/recall, answer exact‑match, and end‑to‑end factual accuracy.  
* **Trade‑off analysis** – “When might you prefer fine‑tuning over few‑shot prompting?” Look for points about latency, cost, and domain shift.  
* **Failure mode probing** – “What happens if the retriever returns irrelevant documents?” A good answer mentions fallback strategies, confidence thresholds, and possible re‑ranking.  
* **Follow‑ups** – “How does context window size affect your design?” or “Can you combine sparse and dense retrieval in the same prompt?” – interviewers test depth of understanding of retrieval mechanics and prompt length constraints.

## Frequently asked questions

### How many examples are optimal for few‑shot retrieval prompting?  
Typically 2–4 examples balance pattern learning and token budget. More examples improve consistency but quickly consume context.

### Should the retrieved passages be concatenated verbatim or summarized?  
Verbosity helps citation accuracy; however, if passages are long, summarise them while preserving key facts and retain a short citation token (e.g., “[1]”).

### Can I use a sparse retriever (BM25) with the same prompt template?  
Yes. The prompt does not depend on the retriever type; just ensure the retrieved text is clean and includes a stable identifier for citation.

### How do I handle multi‑turn conversations?  
Include the last N turns as part of the few‑shot context, and prepend each turn with a speaker tag. Keep the total token count within the model’s limit.

### Is it worth fine‑tuning the LLM on retrieval‑augmented data instead of prompting?  
Fine‑tuning can improve integration of evidence but requires large labeled datasets and incurs compute cost. Few‑shot prompting is preferable when rapid iteration or low‑budget deployment is needed.  

---  

*Related concepts*: [Few‑Shot Prompting vs Parameter‑Efficient Tuning](/library/compare/few-shot-prompting-vs-parameter-efficient-tuning/), [Scaling Laws for Neural Language Models](/library/concepts/scaling-laws-neural-language-models/), [Model Deployment Pipelines for ML Systems](/library/interview-questions/model-deployment-pipelines-for-ml-systems/).
