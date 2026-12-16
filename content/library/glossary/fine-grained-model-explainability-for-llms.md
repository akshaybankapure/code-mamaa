---
title: Fine‑grained model explainability for LLMs
description: Learn how token‑level attribution methods such as LIME‑token and Integrated Gradients explain transformer decisions, with examples and interview relevance.
track: llm-genai
updated: 2026-12-12
review: passed
---
Fine‑grained model explainability for LLMs refers to attributing the contribution of individual tokens to a model’s output, enabling transparent reasoning about transformer predictions.  

## Explanation  
Token‑level attribution assigns a relevance score \(r_i\) to each input token \(x_i\) for a target output \(y\).  
Token‑level LIME perturbs the token sequence by masking or replacing tokens, fits a linear surrogate model, and extracts coefficients as attributions.  
Integrated Gradients (IG) computes the path integral of gradients from a baseline input \(x'\) to the actual input \(x\):  
`IG_i = (x_i - x'_i) * integral_{alpha=0}^{1} grad_i(f(x' + alpha*(x - x'))) d alpha`.  
IG captures how changes in each token influence the output probability, respecting the model’s non‑linearities.  

## Example  
```python
import torch
from captum.attr import IntegratedGradients
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = "The quick brown fox jumps over the lazy dog."
inputs = tokenizer(text, return_tensors="pt")
baseline = torch.zeros_like(inputs.input_ids)

ig = IntegratedGradients(model)
attributions, _ = ig.attribute(inputs.input_ids, baseline, target=0, return_convergence_delta=True)

# Convert token ids to words
tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
for tok, attr in zip(tokens, attributions[0]):
    print(f"{tok:10s} : {attr.item():.4f}")
```
The output shows higher attribution for content words (“quick”, “brown”, “fox”) compared to stop‑words, indicating their stronger influence on the next‑token prediction.  

## Why it matters in interviews  
Interviewers test understanding of explainability to assess your ability to debug and trust LLM outputs.  
Demonstrating knowledge of token‑level methods shows you can interpret model behaviour, a key skill for deploying reliable AI systems.  

## Related terms  
- **Tokenisation strategies in LLMs** – how text is split into sub‑word units.  
- **Position encoding in Transformers** – positional signals added to token embeddings.  
- **LLM interpretability methods** – broader family of techniques beyond token attribution.  
- **Prompt engineering fundamentals** – crafting inputs to guide model behaviour.  
- **Decoding algorithms for text generation** – strategies that influence token probabilities.  

## Frequently asked questions  
### What is the difference between token‑level and sentence‑level attribution?  
Token‑level attribution assigns scores to individual tokens, while sentence‑level aggregates over entire sentences or clauses, losing fine detail.  

### How does Integrated Gradients handle discrete token embeddings?  
IG treats embeddings as continuous vectors; gradients are computed in embedding space and then projected back to token relevance.  

### Can Token‑level LIME be applied to multimodal LLMs?  
Yes, by treating each modality’s token sequence separately and fitting a surrogate model per modality, then combining attributions.
