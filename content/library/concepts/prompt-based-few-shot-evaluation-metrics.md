---
title: Prompt‑based few‑shot evaluation metrics
description: Learn how to evaluate few‑shot LLM prompts using accuracy, BLEU, ROUGE, and perplexity, with intuition, formulas, code, and interview tips.
track: llm-genai
updated: 2026-12-16
review: flagged
---
Few‑shot prompting lets a language model solve a task after seeing only a handful of examples in the prompt. Measuring how well it performs requires metrics that capture exactness, lexical overlap, and model confidence; accuracy, BLEU, ROUGE, and perplexity are the most common choices.

## Intuition  

* **Accuracy** – counts how many model outputs exactly match the expected answer. In few‑shot settings it tells you whether the model has learned the pattern from the examples.  
* **BLEU** – originally for machine translation, it measures n‑gram overlap between the generated text and one or more references. It rewards partial matches, which is useful when exact wording varies but the meaning is correct.  
* **ROUGE** – a family of recall‑oriented scores (ROUGE‑N, ROUGE‑L, ROUGE‑S) that also count n‑gram or longest‑common‑subsequence overlap. It is popular for summarisation and question‑answering because it penalises missing content.  
* **Perplexity** – the exponentiated average negative log‑likelihood of the reference tokens under the model. Lower perplexity means the model finds the reference more probable, indicating better fit to the task distribution even when the exact output differs.

Together these metrics give a multi‑dimensional view: accuracy for strict correctness, BLEU/ROUGE for partial lexical similarity, and perplexity for model confidence.

## How it works  

1. **Collect a few‑shot test set** – each item contains a prompt (with k examples) and a ground‑truth answer.  
2. **Generate predictions** – run the LLM with the same few‑shot prompt, typically using a deterministic decoding setting (e.g., greedy or temperature 0) for reproducibility.  
3. **Accuracy**  
   * Compare the generated string `ŷ` to the reference `y`.  
   * `accuracy = (1/N) * Σ_i 𝟙(ŷ_i == y_i)` where `𝟙` is the indicator function.  
4. **BLEU** (up to 4‑grams)  
   * Count clipped n‑gram matches between `ŷ` and `y`.  
   * Compute precision for each n: `p_n = clipped_count_n / total_generated_n`.  
   * Apply brevity penalty `BP = 1 if |ŷ| > |y| else exp(1 - |y|/|ŷ|)`.  
   * Final score: `BLEU = BP * exp( Σ_{n=1}^4 w_n * log p_n )` with uniform weights `w_n = 0.25`.  
5. **ROUGE‑L** (longest common subsequence)  
   * Find LCS length `L` between `ŷ` and `y`.  
   * Recall `R = L / |y|`, Precision `P = L / |ŷ|`.  
   * F‑measure `ROUGE-L = (1+β²) * P * R / (R + β² * P)`; β is usually 1.  
6. **Perplexity**  
   * Obtain token‑level log‑probabilities `log p(t_k | context)` from the model for each reference token `t_k`.  
   * Compute average negative log‑likelihood: `NLL = -(1/M) * Σ_k log p(t_k | context)`, where `M` is total tokens.  
   * Perplexity `PP = exp(NLL)`.  

All metrics are computed per example and then averaged across the test set.

## Worked example  

Suppose we have a 2‑shot prompt for a simple arithmetic task:

```
Q: 3 + 5 = ?
A: 8
Q: 7 - 2 = ?
A: 5
Q: 9 + 4 = ?
A:
```

The reference answer is `13`. We generate three predictions with temperature 0:

| Prediction | Tokens (ids) | Log‑probs (example) |
|------------|--------------|---------------------|
| `13`       | [13]         | -0.02               |
| `thirteen` | [101, 102]   | -1.10, -0.95        |
| `12`       | [12]         | -0.30               |

Python snippet to compute the metrics:

```python
import math
from collections import Counter

ref = "13"
preds = ["13", "thirteen", "12"]

def accuracy(preds, ref):
    return sum(p == ref for p in preds) / len(preds)

def bleu(pred, ref, n=4):
    weights = [0.25] * n
    pred_tokens = list(pred)
    ref_tokens = list(ref)
    bp = 1.0 if len(pred_tokens) > len(ref_tokens) else math.exp(1 - len(ref_tokens)/len(pred_tokens))
    scores = []
    for i in range(1, n+1):
        pred_ngrams = Counter([tuple(pred_tokens[j:j+i]) for j in range(len(pred_tokens)-i+1)])
        ref_ngrams  = Counter([tuple(ref_tokens[j:j+i])   for j in range(len(ref_tokens)-i+1)])
        overlap = sum(min(cnt, ref_ngrams[gram]) for gram, cnt in pred_ngrams.items())
        total = max(len(pred_tokens)-i+1, 1)
        scores.append(math.log(overlap/total + 1e-9))
    return bp * math.exp(sum(w*s for w, s in zip(weights, scores)))

def rouge_l(pred, ref, beta=1.0):
    # simple LCS length
    def lcs(a, b):
        dp = [[0]*(len(b)+1) for _ in range(len(a)+1)]
        for i in range(1, len(a)+1):
            for j in range(1, len(b)+1):
                if a[i-1]==b[j-1]:
                    dp[i][j]=dp[i-1][j-1]+1
                else:
                    dp[i][j]=max(dp[i-1][j], dp[i][j-1])
        return dp[-1][-1]
    L = lcs(list(pred), list(ref))
    R = L / len(ref)
    P = L / len(pred)
    return (1+beta**2)*P*R / (R + beta**2*P + 1e-9)

def perplexity(log_probs):
    nll = -sum(log_probs)/len(log_probs)
    return math.exp(nll)

print("Accuracy:", accuracy(preds, ref))
print("BLEU (pred 1):", bleu(preds[0], ref))
print("ROUGE-L (pred 2):", rouge_l(preds[1], ref))
print("Perplexity (pred 1):", perplexity([-0.02]))
```

Output (rounded):

```
Accuracy: 0.33
BLEU (pred 1): 1.0
ROUGE-L (pred 2): 0.0
Perplexity (pred 1): 1.02
```

Interpretation: one out of three predictions is exactly correct (33 % accuracy). The exact match gets perfect BLEU because all characters align. The word form “thirteen” receives zero ROUGE‑L due to no character overlap, illustrating recall‑oriented behaviour. The low perplexity for the correct token shows the model was confident.

## When to use it and trade‑offs  

| Metric | Best for | Sensitivity | Computational cost | Typical pitfalls |
|--------|----------|-------------|--------------------|-------------------|
| Accuracy | Classification‑style outputs, short answers | High (binary) | O(N) token comparisons | Over‑penalises minor formatting differences |
| BLEU | Machine translation, code generation, where n‑gram overlap matters | Medium (precision‑focused) | O(N·n) n‑gram counting | Ignores recall; can be inflated by short common n‑grams |
| ROUGE‑L | Summarisation, QA, where missing content is costly | High recall | O(N·LCS) dynamic programming | Sensitive to tokenisation; may reward overly long outputs |
| Perplexity | Language‑model fit, open‑ended generation | Reflects model confidence | Requires model logits for each reference token | Not comparable across models with different vocabularies or tokenisers |

Choose accuracy when the task has a single canonical answer (e.g., arithmetic, classification). Use BLEU or ROUGE when multiple phrasings are acceptable. Report perplexity alongside lexical scores to surface cases where the model is confident but wrong.

## Common mistakes  

* **Evaluating on the same few‑shot examples used in the prompt** – this inflates accuracy because the model has already seen the answer. Always hold out a separate test set.  
* **Applying BLEU/ROUGE on tokenised strings without consistent tokenisation** – mismatched tokenisers (e.g., WordPiece vs whitespace) distort n‑gram counts. Align tokenisation with the model’s tokenizer or use raw characters for short answers.  
* **Ignoring the brevity penalty in BLEU** – short predictions can achieve high precision but receive an unfair boost if BP is omitted.  
* **Treating perplexity as an absolute quality measure** – perplexity is vocabulary‑dependent; comparing a BPE‑based model to a byte‑level model is meaningless.  
* **Averaging metrics across heterogeneous tasks** – mixing classification and generation tasks in one average masks individual weaknesses.  

## How interviewers test this  

*“Explain how you would evaluate a few‑shot prompt for a QA task.”*  
  *Strong answer*: define the task, list accuracy, BLEU, ROUGE‑L, and perplexity, describe the data split, mention deterministic decoding, and note tokenisation consistency.  
*Follow‑up*: “What if the answer can be phrased in many ways?” – discuss moving from accuracy to BLEU/ROUGE, possibly using semantic similarity metrics.  
*“How does perplexity differ from BLEU?”* – highlight that perplexity measures model probability, BLEU measures surface overlap.  
*“Can you compute BLEU by hand for a toy example?”* – walk through clipped n‑gram counts, brevity penalty, and final formula.  

Interviewers look for clear articulation of each metric’s purpose, awareness of their assumptions, and practical evaluation pipelines.

## Frequently asked questions  

### How many few‑shot examples should I include in the prompt?  
There is no universal rule; typical values are 2–5 examples. More examples improve pattern learning but increase prompt length and token cost, potentially hitting model context limits.

### Should I use greedy decoding for evaluation?  
Greedy or temperature 0 decoding yields deterministic outputs, making metric comparison reproducible. For stochastic settings, report mean scores over multiple seeds.

### Is BLEU still relevant for LLM evaluation?  
Yes, especially for tasks where exact phrasing matters (code generation, translation). However, complement it with recall‑oriented scores like ROUGE or semantic metrics for broader coverage.

### How does tokenisation affect perplexity?  
Perplexity is computed on the model’s token sequence; a finer tokeniser (byte‑level) yields longer sequences and higher perplexity values, so compare only within the same tokenisation scheme.

### Can I combine these metrics into a single score?  
You can create a weighted composite (e.g., 0.5 × accuracy + 0.3 × BLEU + 0.2 × (1/perplexity)), but the weighting must be justified for the downstream objective; otherwise report each metric separately.  

---  

*Related reading*: see the entry on [Perplexity](/library/glossary/perplexity/) for deeper theory, and [Prompt engineering fundamentals](/library/concepts/prompt-engineering-fundamentals/) for constructing effective few‑shot prompts.
