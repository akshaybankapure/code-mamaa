---
title: Curriculum learning strategy in deep nets
description: Learn how curriculum learning orders training data by difficulty, why it aids optimisation, and see a simple scheduling example for deep nets.
track: deep-learning
updated: 2026-12-11
review: passed
---
Curriculum learning orders training examples by increasing difficulty, presenting the model with easy samples first and gradually introducing harder ones.  
This strategy can smooth the optimisation landscape, reduce gradient noise early on, and help the network converge to better minima.  

## Explanation  
Curriculum learning defines a difficulty metric \(d(x)\) for each training example \(x\).  
Training proceeds by sampling from a distribution that favours low‑\(d(x)\) examples and gradually shifts the sampling probability \(p_t(x)\) towards higher‑difficulty samples as training time \(t\) increases.  
A common schedule is  
\(p_t(x) \propto \exp(-\lambda_t d(x))\)  
with \(\lambda_t\) decreasing over epochs, so that early epochs focus on easy data and later epochs expose the model to harder cases.  

## Example  
Suppose a dataset of 10 000 images, each assigned a difficulty score between 0 and 1.  
A simple linear schedule:  

```python
import numpy as np

difficulties = np.random.rand(10000)  # 0 (easy) to 1 (hard)
epochs = 20
for epoch in range(epochs):
    # weight easy examples more at start
    lambda_t = 1 - epoch / epochs
    probs = np.exp(-lambda_t * difficulties)
    probs /= probs.sum()
    batch_indices = np.random.choice(10000, size=128, p=probs)
    # train on batch_indices...
```

At epoch 0, \(\lambda_0 = 1\) heavily favours easy samples; by epoch 19, \(\lambda_{19} \approx 0\) and sampling becomes uniform.  

## Why it matters in interviews  
Interviewers ask about curriculum learning to assess understanding of optimisation dynamics and data‑driven training strategies.  
Explain how it mitigates gradient noise, improves generalisation, and can be combined with learning‑rate schedulers.  
Show a concrete scheduling formula to demonstrate practical implementation.  

## Related terms  
- **Learning rate schedulers** – adjusting step size over epochs.  
- **Data augmentation pipelines** – transforming data to increase diversity.  
- **Self‑supervised vision pretraining** – using proxy tasks to initialise models.  
- **Contrastive loss variants** – training with similarity‑based objectives.  
- **Weight decay vs L2 regularisation** – controlling model complexity.  

## Frequently asked questions  
### What is the difference between curriculum learning and transfer learning?  
Curriculum learning orders examples within a single task; transfer learning moves knowledge from one task to another.  

### Can curriculum learning be applied to unsupervised settings?  
Yes, by defining difficulty via reconstruction error or other proxy metrics, examples can be staged progressively.  

### Does curriculum learning always improve performance?  
Not guaranteed; effectiveness depends on a reliable difficulty metric and the model’s capacity.
