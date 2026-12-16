---
title: Masked language modelling objective in transformers
description: Learn how transformers use masked language modelling, the masking strategy, loss calculation, and why it produces contextual embeddings for interview prep
track: deep-learning
updated: 2026-12-11
review: passed
---
A transformer learns to predict missing tokens in a sentence by masking them during training. The model is trained to minimise the cross‑entropy between the predicted distribution for each masked token and the true token.  

## Explanation  
In masked language modelling (MLM), a fixed percentage (typically 15 %) of tokens in the input sequence are replaced with a special `[MASK]` token. The model receives the masked sequence and must output a probability distribution over the vocabulary for every position. The loss is computed only for the masked positions:  

`loss = -∑_{i∈mask} log p_i(target_i)`  

where `p_i` is the softmax probability for the true token at position `i`. The rest of the tokens are ignored in the loss but still contribute to the transformer’s self‑attention computation, allowing the network to learn context from surrounding words.  

The MLM objective forces the encoder to build representations that capture bidirectional context, because the prediction of a masked word depends on both its left and right neighbours. This contrasts with left‑to‑right language models, which only see preceding tokens.  

## Example  
```python
import torch
from transformers import BertTokenizer, BertForMaskedLM

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
text = "The quick brown fox jumps over the lazy dog."
inputs = tokenizer(text, return_tensors='pt')
# Manually mask the word 'brown'
inputs['input_ids'][0, 3] = tokenizer.mask_token_id

model = BertForMaskedLM.from_pretrained('bert-base-uncased')
outputs = model(**inputs)
logits = outputs.logits
mask_index = (inputs['input_ids'] == tokenizer.mask_token_id).nonzero(as_tuple=True)[1]
# mask_index is a 1‑D tensor; convert to a Python int for indexing
mask_index = mask_index.item()
predicted_token_id = logits[0, mask_index].argmax(dim=-1).item()
print(tokenizer.decode([predicted_token_id]))  # → 'brown'
```  

The loss for this example is `-log(p('brown'))` at the masked position.  

## Why it matters in interviews  
Interviewers often ask about self‑supervised objectives and how they enable large‑scale pretraining. MLM demonstrates a simple yet powerful way to learn contextual embeddings without labels, a core concept behind models like BERT and RoBERTa. Understanding the masking strategy, loss computation, and its effect on representation quality is essential for roles involving NLP model design or research.  

## Related terms  
- **Masked token** – the `[MASK]` placeholder used in MLM.  
- **Cross‑entropy loss** – the objective function applied to the predicted distribution.  
- **Bidirectional context** – information from both left and right of a token.  
- **Self‑attention** – mechanism that allows every token to attend to all others.  
- **Pretraining objective** – a task used to initialise models before fine‑tuning.  

## Frequently asked questions  
### What percentage of tokens are typically masked?  
Around 15 % of tokens are chosen at random; 80 % of those are replaced with `[MASK]`, 10 % with a random token, and 10 % left unchanged to prevent the model from over‑relying on the mask symbol.  

### Why not mask all tokens?  
Masking too many tokens reduces the amount of context available for prediction, making the task too hard and slowing convergence.  

### How does MLM differ from next‑sentence prediction?  
MLM predicts individual tokens, while next‑sentence prediction (NSP) determines if two sentences follow each other. NSP is no longer used in newer models like RoBERTa, which rely solely on MLM.
