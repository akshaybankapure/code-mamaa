---
title: Model‑to‑model transfer learning for tabular data
description: Learn how fine‑tuning a pre‑trained tabular model on a new dataset reduces data needs, the mechanics of feature reuse, and interview questions around this...
track: mlops
updated: 2026-12-13
review: passed
---
Fine‑tuning a pre‑trained tabular model means taking a model trained on a large source dataset and updating its weights on a target dataset with fewer samples. The goal is to reuse learned feature representations while adapting to the new task, thereby reducing the amount of data required to achieve competitive performance.  

## Explanation  
The pre‑trained model learns a mapping \(f_{\theta}(x)\) from input features \(x\) to an output (e.g., logits). The hidden representation is given by \(h = g_{\theta}(x)\). During fine‑tuning, the parameters \(\theta\) are updated with gradients computed on the target data, often with a smaller learning rate \(\eta_{\text{ft}}\) than used in the original training. This preserves useful low‑level feature detectors while allowing higher‑level layers to specialise. The loss function remains the same (e.g., cross‑entropy for classification), but the optimisation target shifts to the target distribution.  

Feature reuse occurs because many tabular features (e.g., age, income, categorical codes) have similar statistical properties across domains. By freezing early layers or applying a small adaptation layer, the model can transfer knowledge about interactions and non‑linearities without relearning them from scratch.  

## Example  
Suppose a model trained on 1 M rows from a retail transaction dataset achieves 0.85 AUC on a held‑out test set. A new banking fraud dataset contains only 10 k rows.  
```python
# Load pre‑trained model
model = TabNet()  # Load pretrained weights separately if available

# Freeze early layers
for name, param in model.named_parameters():
    if 'encoder' in name:
        param.requires_grad = False

# Fine‑tune on banking data
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
criterion = torch.nn.BCEWithLogitsLoss()
for epoch in range(5):
    for batch in dataloader:
        logits = model(batch.x)
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```
After fine‑tuning, the model achieves 0.90 AUC, outperforming a model trained from scratch on the same 10 k rows.  

## Why it matters in interviews  
Interviewers often ask how to handle limited data in production. Demonstrating knowledge of fine‑tuning shows you can leverage transfer learning to reduce training time and data requirements. Understanding which layers to freeze, how to adjust learning rates, and how to evaluate transfer performance reflects a mature MLOps mindset.  

## Related terms  
- **Feature Engineering for Tabular Data** – manual creation of features before model training.  
- **Model Versioning and Registry Management** – tracking model artefacts and deployments.  
- **Data Versioning for Training Pipelines** – ensuring reproducibility of training data.  
- **Monitoring Model Performance in Production** – detecting degradation after deployment.  
- **Model Drift Detection Techniques** – identifying changes in data distribution over time.  

## Frequently asked questions  
### What is the difference between fine‑tuning and feature extraction?  
Fine‑tuning updates model weights on the target data, while feature extraction freezes all layers and uses the pre‑trained representation as input to a new classifier.  

### How do I decide which layers to freeze?  
A common heuristic is to freeze the first 50–70 % of layers, especially those that capture generic patterns, and fine‑tune the remaining layers that capture task‑specific interactions.  

### Can I use a pre‑trained model from a different domain?  
Yes, if the feature space overlaps (e.g., both use numerical and categorical variables). However, performance gains diminish as domain dissimilarity increases; in such cases, a hybrid approach with domain‑specific pre‑training may be preferable.
