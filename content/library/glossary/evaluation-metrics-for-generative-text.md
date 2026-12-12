---
title: Evaluation metrics for generative text
description: Learn how BLEU, ROUGE, METEOR and human‑judgement metrics evaluate generative text, with formulas, a worked example, and interview relevance.
track: llm-genai
updated: 2026-12-11
review: flagged
---
Generative text evaluation metrics quantify how well a model’s output matches reference text. BLEU, ROUGE and METEOR are automatic, n‑gram‑based measures; human‑judgement metrics capture fluency, relevance and coherence.  

## Explanation  
BLEU (Bilingual Evaluation Understudy) measures precision of n‑grams up to a chosen order, applying a brevity penalty to discourage short outputs:  
brevity_penalty = exp(1 - ref_len / cand_len)  
BLEU = brevity_penalty * exp(∑_n log(p_n))  
where p_n is the clipped precision for n‑grams.  

ROUGE (Recall-Oriented Understudy for Gisting Evaluation) focuses on recall of overlapping units, most commonly ROUGE‑L which uses the longest common subsequence (LCS):  
ROUGE‑L = (β² + 1) * (R * P) / (β² * R + P)  
with R = LCS / ref_len and P = LCS / cand_len.  

METEOR aligns tokens by exact match, stem, synonym, and then computes a harmonic mean of precision and recall, weighted by a fragmentation penalty that discourages disjoint matches.  

Human‑judgement metrics are subjective ratings (e.g., Likert scales for fluency, relevance, coherence) collected via crowd‑sourcing or expert panels. They capture aspects automatic metrics miss, such as contextual appropriateness or style.  

## Example  
Suppose a reference sentence:  
`The quick brown fox jumps over the lazy dog.`  

Candidate 1: `The quick brown fox jumps over dog.`  
Candidate 2: `A fast brown fox leaps above the lazy dog.`  

**BLEU (1‑gram)**  
Candidate 1: precision = 5/7 = 0.714  
Candidate 2: precision = 5/9 = 0.556  
Brevity penalty = 1 (both > reference length).  
BLEU₁ = 0.714 vs 0.556 → Candidate 1 scores higher.  

**ROUGE‑L**  
LCS for Candidate 1 = 6 tokens, for Candidate 2 = 7 tokens.  
ROUGE‑L₁ = 0.857, ROUGE‑L₂ = 0.889 → Candidate 2 better on recall.  

**METEOR** (simplified)  
Candidate 1: precision = 0.714, recall = 0.714 → F1 = 0.714  
Candidate 2: precision = 0.556, recall = 0.889 → F1 = 0.667 → Candidate 1 wins.  

Human judges might rate Candidate 2 higher for naturalness, illustrating the trade‑off.  

## Why it matters in interviews  
Interviewers test understanding of metric trade‑offs: precision vs recall, n‑gram order, and the need for human evaluation. Candidates should explain how each metric aligns with different downstream goals (e.g., summarisation vs translation). Demonstrating a concrete calculation shows depth of knowledge and ability to interpret results.  

## Related terms  
- **Perplexity** – measures how well a probability model predicts a sample.  
- **ROUGE‑S** – recall‑based skip‑bigram overlap metric.  
- **BLEURT** – learned, reference‑based metric using BERT embeddings.  
- **Human‑evaluation protocols** – guidelines for consistent subjective scoring.  
- **Automatic summarisation metrics** – specialised ROUGE variants for summarisation tasks.  

## Frequently asked questions  
### What is the main limitation of BLEU?  
BLEU focuses on precision and ignores recall; it also penalises short outputs via brevity penalty, which can distort scores for creative generation tasks.  

### Why are human metrics still necessary?  
Automatic metrics cannot capture context, style, or pragmatic appropriateness; human ratings provide a ground truth for these qualitative aspects.  

### Can METEOR replace BLEU?  
METEOR offers better correlation with human judgment in some domains, but it is computationally heavier and still relies on n‑gram overlap; many pipelines use both for complementary insights.
