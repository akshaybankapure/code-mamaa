---
title: Decoding algorithms for text generation
description: Learn how greedy, beam, top‑k, and nucleus decoding work, their trade‑offs in diversity, quality, and compute, and how interviewers probe your understanding.
track: llm-genai
updated: 2026-12-14
review: passed
---
What decoding algorithm a language model uses determines the balance between fluency, relevance, and diversity of generated text, and directly impacts latency and resource usage in production systems. Understanding greedy, beam, top‑k, and nucleus sampling lets you choose the right strategy for a given application and answer interview questions with confidence.  

## Intuition  

Greedy decoding always picks the most likely next token. It is fast and deterministic but often gets stuck in generic or repetitive output because it never explores alternatives.  

Beam search keeps several partial hypotheses (the “beam”) alive at each step, expanding each with **all possible next‑token candidates** (or optionally a limited set) and retaining only the best‑scoring beams. This yields higher‑quality sentences than greedy while still favouring high‑probability paths, but the search can be narrow and still produce bland text.  

Top‑k sampling limits the next‑token distribution to the *k* most probable tokens and samples from this truncated set. By injecting randomness, it increases lexical variety at the cost of occasional incoherence.  

Nucleus (top‑p) sampling chooses the smallest set of tokens whose cumulative probability exceeds *p* (e.g., 0.9) and samples from that dynamic set. It adapts the truncation size to the shape of the distribution, offering a better balance between diversity and relevance than a fixed *k*.  

All four methods start from the same softmax logits; they differ only in how they turn a probability vector into a concrete token choice.  

## How it works  

1. **Obtain logits** `z_t` for the current step *t* from the model.  
2. **Convert to probabilities** `p_t = softmax(z_t)`.  
3. **Apply the decoding rule**:  

   *Greedy*  
   - `token_t = argmax_i p_t[i]`  

   *Beam* (beam width **B**)  
   - For each hypothesis `h` in the beam, compute `p_t` and extend `h` with **all** possible next tokens (or a limited set).  
   - Score each extended hypothesis with the sum of log‑probabilities (or a length‑normalised score).  
   - Keep the **B** highest‑scoring hypotheses for the next step.  
   - Stop when all hypotheses generate an end‑of‑sequence token or reach max length.  

   *Top‑k* (**k**)  
   - Sort `p_t` descending, keep the first *k* entries, renormalise: `p'_t = p_t[0:k] / sum(p_t[0:k])`.  
   - Sample `token_t ~ Categorical(p'_t)`.  

   *Nucleus (top‑p)* (**p** ∈ (0,1])  
   - Sort `p_t` descending, compute cumulative sum `cumsum`.  
   - Find smallest set `S` such that `sum_{i∈S} p_t[i] ≥ p`.  
   - Renormalise over `S` and sample.  

4. **Append** the selected token to the output sequence and repeat from step 1 until termination.  

Key formulas (plain text):  

- `softmax(z)_i = exp(z_i) / sum_j exp(z_j)`  
- Beam score (log‑prob) for hypothesis *h*: `score(h) = sum_{t=1}^{|h|} log p_t[token_t]`  
- Top‑k renormalisation: `p'_i = p_i / sum_{j=1}^{k} p_j` for *i* ≤ *k*  
- Nucleus renormalisation: `p'_i = p_i / sum_{j∈S} p_j` for *i* ∈ *S*  

The beam search can be augmented with length penalties (`score' = score / (|h|^α)`) to avoid overly short outputs, a detail often discussed in interviews.  

## Worked example  

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])   # vocab size 4
probs = F.softmax(logits, dim=-1).squeeze()
print("softmax:", probs.tolist())
# Greedy
greedy = torch.argmax(probs).item()
print("greedy token:", greedy)

# Top‑k (k=2)
k = 2
topk_vals, topk_idx = torch.topk(probs, k)
topk_probs = topk_vals / topk_vals.sum()
sample_k = torch.multinomial(topk_probs, 1).item()
token_k = topk_idx[sample_k].item()
print("top‑k token:", token_k)

# Nucleus (p=0.8)
p = 0.8
sorted_probs, sorted_idx = torch.sort(probs, descending=True)
cumsum = torch.cumsum(sorted_probs, dim=0)
cutoff = (cumsum >= p).nonzero()[0].item() + 1
nucleus_idx = sorted_idx[:cutoff]
nucleus_probs = sorted_probs[:cutoff] / sorted_probs[:cutoff].sum()
sample_p = torch.multinomial(nucleus_probs, 1).item()
token_p = nucleus_idx[sample_p].item()
print("nucleus token:", token_p)
```

Running the snippet yields:  

- softmax: `[0.61, 0.22, 0.14, 0.03]`  
- greedy token: `0` (the highest‑probability token)  
- top‑k token: either `0` or `1` depending on the random draw  
- nucleus token: either `0` or `1` (the cumulative probability exceeds 0.8 after the first two tokens)  

For beam search, imagine a beam width of 2 and a two‑step generation. After the first step the beam contains hypotheses `[0]` (score ≈ log 0.61) and `[1]` (score ≈ log 0.22). Expanding each with the same logits gives four candidates; the two with highest cumulative log‑probability are kept for the second step.  

## When to use it and trade‑offs  

| Method   | Diversity | Typical quality | Compute (per token) | When to pick |
|----------|-----------|-----------------|---------------------|--------------|
| Greedy   | Low       | High for deterministic tasks (e.g., code completion) | O(vocab) for softmax only | Latency‑critical, need reproducibility |
| Beam (B = 4‑8) | Medium‑Low | Often best BLEU/ROUGE scores | O(B × vocab) for scoring | Machine translation, summarisation where fluency matters |
| Top‑k (k = 10‑50) | Medium‑High | Slightly lower than beam, more creative | O(V log V) to obtain top‑k, then O(k) for sampling | Chatbots, story generation where variety is valued |
| Nucleus (p = 0.9) | High | Good balance; avoids long tails of low‑probability tokens | O(V log V) for sorting (truncation itself is cheap) | Open‑ended generation, instruction‑following models |

Beam search is the most compute‑intensive because it maintains multiple hypotheses and needs length normalisation. Top‑k and nucleus add only a sorting step; their extra cost is negligible compared to the model forward pass.  

## Common mistakes  

* **Confusing probability with rank** – Selecting the top‑k tokens by probability is correct; picking the k‑th highest token as the output is not.  
* **Ignoring length penalty** – Without it, beam search often prefers short sentences because the product of probabilities shrinks with length.  
* **Using a static k for all steps** – The distribution’s entropy changes across a generation; a fixed k can be too restrictive early on and too permissive later. Nucleus sampling mitigates this.  
* **Sampling after renormalisation error** – Forgetting to renormalise the truncated distribution leads to biased samples.  
* **Mixing deterministic and stochastic steps** – Switching from greedy to sampling mid‑generation without a clear rationale can produce incoherent text.  

## How interviewers test this  

* **Conceptual question** – “Explain greedy, beam, top‑k, and nucleus decoding. When would you choose each?” A strong answer outlines the algorithm, mentions trade‑offs, and cites an example use‑case.  
* **Complexity probe** – “What is the time‑complexity of beam search with width B and vocab size V?” Expect `O(B × V)` per step, plus any sorting overhead for top‑k/p.  
* **Implementation sketch** – “Write pseudocode for nucleus sampling.” Interviewers look for sorting, cumulative sum, cutoff, renormalisation, and sampling.  
* **Follow‑up on quality** – “Why does beam search sometimes produce repetitive output?” Answer should reference the lack of stochasticity and the tendency to converge on high‑probability loops.  
* **Optimization angle** – “How does the KV cache affect decoding speed?” A concise link to [KV cache in LLM inference explained](/library/concepts/kv-cache/) and an explanation that caching past keys/values removes recomputation of earlier layers, which is crucial for beam search where many hypotheses share prefixes.  

## Frequently asked questions  

### How does beam width affect output quality?  
Increasing the beam width allows the search to consider more hypotheses, typically improving BLEU or ROUGE scores up to a point. Beyond a width of ~8‑10, gains diminish and diversity drops because the beam still favours the highest‑probability paths.  

### Can I combine beam search with sampling?  
Yes. Techniques like “stochastic beam search” or “beam sampling” replace the deterministic top‑k selection at each expansion with a sampled subset, aiming to retain beam’s global view while adding diversity.  

### Why is nucleus sampling preferred over top‑k in many open‑ended tasks?  
Top‑k uses a fixed number of tokens regardless of distribution shape; when the probability mass is concentrated, *k* may include many low‑probability tokens, hurting quality. Nucleus adapts the truncation size so that only the most relevant mass (e.g., 90 %) is kept, leading to more consistent fluency.  

### Does greedy decoding ever outperform sampling?  
For tasks with a single correct answer—code generation, factual QA, or deterministic translation—greedy often matches or exceeds sampled outputs because randomness can introduce errors.  

### How do length penalties interact with beam search?  
A length penalty (`score' = score / (len^α)`) discourages the beam from favouring short hypotheses, helping to generate complete sentences. Setting α too high can over‑inflate long, low‑quality outputs, so tuning is required per dataset.  

---  

Understanding these decoding strategies equips you to optimise generation quality, control latency, and answer interview scenarios that probe both theory and practical system design.
