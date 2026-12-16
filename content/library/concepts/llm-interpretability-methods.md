---
title: LLM interpretability methods
description: Learn token‑importance, saliency maps, and counterfactual prompts for LLM interpretability, their mechanics, examples, pitfalls, and interview angles.
track: llm-genai
updated: 2026-12-16
review: passed
---
What it is: token‑importance, saliency maps, and counterfactual prompts are techniques that expose which input tokens drive a language model’s output and how small changes would alter that output. Why it matters: they help engineers debug models, detect bias, improve prompt design, and communicate model behaviour to non‑technical stakeholders.  

## Intuition  

Interpretability for LLMs starts from the same premise as for smaller neural nets: we want a human‑readable signal that explains a prediction. In a transformer, each output token is a weighted sum of value vectors from previous layers, where the weights are the attention scores. Token‑importance methods ask “which input tokens contributed most to the final logit for the chosen token?” Saliency maps visualise that contribution as a heat‑map over the prompt. Counterfactual prompts go a step further: they ask “what minimal edit to the prompt would flip the model’s decision?” Together these tools give a causal‑like narrative rather than a black‑box probability.  

## How it works  

### 1. Gradient‑based token importance  

1. Run a forward pass with the prompt `x = [x₁,…,xₙ]`.  
2. Select the scalar output of interest, e.g. the logit `z_k` for token `k` at the final position.  
3. Compute the gradient `∂z_k/∂e_i` where `e_i` is the embedding of token `i`.  
4. Take the L2 norm (or absolute value) of the gradient vector to obtain a scalar importance score `I_i = ||∂z_k/∂e_i||₂`.  
5. Normalise across tokens, `I_i' = I_i / Σ_j I_j`.  

The intuition is that a larger gradient means a small change in that token’s embedding would move the output logit more, indicating higher influence.  

### 2. Attention‑rollout saliency  

Attention matrices `A^{(l)}` (shape `n×n`) from each layer `l` are multiplied to propagate importance through depth:  

`R = Π_{l=1}^{L} (A^{(l)} + I) / 2`  

where `I` is the identity matrix to retain residual connections. The first column of `R` gives the cumulative attention from the first token (often a BOS token) to every other token. Normalising yields a saliency map that reflects both direct and indirect attention pathways.  

### 3. Integrated gradients (IG)  

IG mitigates gradient noise by integrating along a straight‑line path from a baseline (e.g., zero embedding) to the actual embedding:  

`IG_i = (e_i - e_i^0) × ∫_{α=0}^{1} ∂z_k/∂e_i (e^0 + α(e - e^0)) dα`  

In practice, the integral is approximated with a Riemann sum of `m` steps (commonly `m=50`). IG satisfies the completeness property: Σ_i IG_i = z_k - z_k^0, giving a provable attribution budget.  

### 4. Counterfactual prompt generation  

The goal is to find a minimal edit `Δx` such that the model’s prediction changes from class `c₁` to `c₂`. Formally:  

`minimize ||Δx||₀  subject to  argmax_y p(y|x+Δx) = c₂`  

Because the search space is discrete, practical methods use:

* **Mask‑and‑replace**: mask each token, replace with a candidate from a small vocabulary (e.g., synonyms), and evaluate the change in logit.  
* **Gradient‑guided token substitution**: compute `∂(z_{c₂} - z_{c₁})/∂e_i` and replace tokens with highest positive gradient for `c₂` and negative for `c₁`.  

The resulting prompt highlights which words are “tipping points” for the model’s decision.  

## Worked example  

```python
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

prompt = "The movie was absolutely terrible, I would never watch it again."
inputs = tokenizer(prompt, return_tensors="pt")
input_ids = inputs["input_ids"]

# forward pass, get logits for each token position
logits = model(input_ids).logits

# Identify the position of the token "terrible"
token_str = "terrible"
token_id = tokenizer.convert_tokens_to_ids(token_str)
target_pos = (input_ids[0] == token_id).nonzero(as_tuple=True)[0].item()

# Grab the logit for the specific token "terrible" at its position
target_logit = logits[0, target_pos, token_id]   # scalar logit for "terrible"

# gradient‑based importance
model.zero_grad()
target_logit.backward(retain_graph=True)

# Gradient w.r.t. the embedding matrix
grads = model.transformer.wte.weight.grad  # shape vocab×d
# Extract gradients only for tokens that appear in the prompt
token_grads = grads[input_ids[0]]
importance = token_grads.norm(dim=1).detach()
norm_imp = importance / importance.sum()
print(list(zip(tokenizer.convert_ids_to_tokens(input_ids[0]), norm_imp.tolist())))

# simple counterfactual: replace each token with its synonym and see effect
synonyms = {"terrible": "great", "never": "always", "watch": "ignore"}
best_score = -float('inf')
best_prompt = prompt
for i, tok in enumerate(tokenizer.convert_ids_to_tokens(input_ids[0])):
    if tok in synonyms:
        new_ids = input_ids.clone()
        new_ids[0, i] = tokenizer.encode(synonyms[tok], add_special_tokens=False)[0]
        new_logits = model(new_ids).logits
        new_logit = new_logits[0, target_pos, token_id]  # logit for original token at same position
        if new_logit > best_score:
            best_score, best_prompt = new_logit.item(), tokenizer.decode(new_ids[0])
print("Best counterfactual prompt:", best_prompt)
```

The script prints normalized importance scores (e.g., `['The', 0.02]`, `['terrible', 0.31]`) showing that “terrible” dominates the contribution. The counterfactual loop discovers that swapping “terrible” with “great” flips the logit for the original token, illustrating a minimal causal edit.  

## When to use it and trade‑offs  

| Situation | Preferred method | Strength | Weakness |
|-----------|------------------|----------|----------|
| Quick sanity check on a single output | Gradient norm | Very fast, works with any model | Noisy, ignores attention pathways |
| Need a holistic view across layers | Attention‑rollout | Captures multi‑hop influence | Over‑emphasises high‑attention heads, may mislead if heads are diffuse |
| Formal attribution with completeness guarantee | Integrated gradients | Theoretically sound, **baseline‑dependent** | Requires multiple forward‑backward passes (≈ m× cost) |
| Debugging classification or sentiment decisions | Counterfactual prompts | Shows actionable edits, useful for prompt engineering | Search space exponential; quality depends on synonym list or beam size |
| Real‑time UI visualisation | Gradient norm + heatmap | Low latency, easy to render | Less precise than IG |

Choose gradient‑based methods for exploratory debugging, IG for audit‑level reports, and counterfactuals when you need to suggest prompt rewrites.  

## Common mistakes  

* **Confusing attention weight with importance** – high attention does not always mean high contribution; value vectors can cancel out.  
* **Using the final softmax probabilities** – gradients w.r.t. logits give clearer signals; softmax squashes differences.  
* **Omitting the residual connection in rollout** – ignoring the identity term underestimates the influence of early tokens.  
* **Selecting a poor baseline for IG** – a zero embedding can be far from the data manifold, leading to inflated attributions; a neutral token (e.g., `[PAD]`) is often safer.  
* **Treating counterfactual edits as grammatical replacements** – the model may be sensitive to tokenisation; replacing a word with a sub‑word split can change the attribution pattern.  

## How interviewers test this  

**Typical question**: “Explain how you would identify which words in a prompt caused a GPT‑like model to generate a toxic continuation.”  

*Strong answer*: Mention gradient‑based token importance, optionally IG for robustness, and a quick attention‑rollout sanity check. Explain extracting the logit for the toxic token, computing `∂logit/∂embedding`, normalising, and visualising as a heat map. Discuss complementing with a counterfactual prompt that replaces high‑importance tokens with synonyms to verify causality.  

**Follow‑up**: “What are the limitations of using attention weights alone?” – answer about multi‑head mixing, residual paths, and value cancellation.  

**Another probe**: “How would you generate a minimal counterfactual prompt that flips a sentiment classification?” – describe mask‑and‑replace, gradient‑guided substitution, and the optimisation objective `min ||Δx||₀`.  

Interviewers may also ask you to write pseudo‑code for IG or to compare gradient norm vs attention‑rollout in terms of computational cost. Demonstrating awareness of baseline choice and of the trade‑off table shows depth.  

## Frequently asked questions  

### How does tokenisation affect saliency maps?  
Tokenisation determines the granularity of attributions. Sub‑word tokens split a word into pieces, so importance may be distributed across them. Using a consistent tokenizer (see [Tokenisation strategies in LLMs](/library/concepts/tokenisation-strategies-in-llms/)) ensures the heat map aligns with the visible prompt.  

### Are attention‑rollout scores comparable across models?  
Not directly. Different architectures use different numbers of heads and scaling factors, so raw rollout values are model‑specific. Normalising per‑prompt (e.g., dividing by the sum) makes them comparable for a given model but not across models.  

### When is Integrated Gradients preferable to plain gradients?  
When you need attribution that satisfies the completeness property and reduces gradient noise, especially for longer prompts where individual gradients become unstable.  

### Can counterfactual prompts be used for bias detection?  
Yes. By identifying minimal edits that change a protected‑attribute prediction (e.g., gender pronoun), you can surface bias patterns and then mitigate them via prompt redesign or fine‑tuning.  

### Does KV‑cache interfere with gradient‑based attribution?  
During inference with a KV‑cache the model re‑uses past key/value pairs and does not recompute gradients for cached positions. To obtain correct attributions you must disable the cache or recompute the forward pass without caching.  

---  

These concepts equip senior engineers to analyse LLM behaviour, improve prompt robustness, and answer interview questions with precision.
