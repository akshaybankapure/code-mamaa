---
title: Contrastive learning for sentence embeddings
description: Learn how SimCSE and InfoNCE train sentence embeddings, the loss formula, evaluation metrics, and interview relevance.
track: llm-genai
updated: 2026-12-12
review: flagged
---
Contrastive learning for sentence embeddings trains a model to map semantically similar sentences close together in vector space while pushing dissimilar ones apart.  

## Explanation  
SimCSE (Simple Contrastive Sentence Embedding) is a self‑supervised method that uses a pre‑trained transformer (e.g., BERT) as an encoder. For each input sentence, two independent dropout masks produce two correlated views; the encoder outputs two vectors `z_i` and `z_i'`. The contrastive objective is the InfoNCE loss, which for a batch of size `N` is  

```
L = -1/N * sum_i log( exp(sim(z_i, z_i')) / sum_{j≠i} exp(sim(z_i, z_j)) )
```

where `sim(a,b) = a·b / (||a|| ||b||)` is cosine similarity. The denominator contains all other sentences in the batch as negatives, encouraging the model to distinguish the true pair from many distractors.  

SimCSE can be trained in a supervised variant where paraphrase pairs are used as positives and non‑paraphrases as negatives, but the core loss remains InfoNCE.  

## Example  
```python
import torch, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModel.from_pretrained('bert-base-uncased')

sentences = ["The cat sits on the mat.", "A feline is on the rug."]
inputs = tokenizer(sentences, return_tensors='pt', padding=True, truncation=True)

# Two dropout views
z1 = model(**inputs, output_hidden_states=False).pooler_output
z2 = model(**inputs, output_hidden_states=False).pooler_output

# Normalise
z1 = F.normalize(z1, dim=1)
z2 = F.normalize(z2, dim=1)

# InfoNCE loss
sim_matrix = torch.mm(z1, z2.t())
logits = sim_matrix / 0.07  # temperature
labels = torch.arange(len(sentences))
loss = F.cross_entropy(logits, labels)
loss.backward()
```

With a batch of 4 sentences the loss will compare each pair against 3 negatives.  

## Why it matters in interviews  
Interviewers often ask how to learn sentence embeddings without labelled data and how to evaluate semantic similarity. Understanding SimCSE and InfoNCE shows familiarity with self‑supervised contrastive objectives, negative sampling, and cosine similarity. It also demonstrates ability to implement and tune a transformer‑based encoder for downstream tasks like clustering or retrieval.  

## Related terms  
- **Contrastive loss** – general family of objectives that maximise similarity of positives and minimise similarity of negatives.  
- **Cosine similarity** – normalised dot product used as similarity metric in embeddings.  
- **Self‑supervised learning** – training signals derived from the data itself, e.g., dropout views in SimCSE.  
- **Negative sampling** – selecting a subset of negatives to approximate the full softmax in InfoNCE.  
- **Sentence‑level embeddings** – vectors representing entire sentences, as opposed to token‑level embeddings.  

## Frequently asked questions  
### What is the role of temperature in InfoNCE?  
The temperature parameter scales the logits before softmax. Lower temperatures sharpen the distribution, making the model focus more on hard negatives; higher temperatures smooth it.  

### How do you evaluate sentence embeddings?  
Common metrics include cosine‑similarity‑based recall@k on benchmark datasets (e.g., STS-B) and clustering purity or NMI on downstream tasks.  

### Can SimCSE be used with other encoders?  
Yes, any transformer or sentence encoder that outputs a fixed‑size vector can be plugged into the SimCSE framework; the loss formulation remains unchanged.
