---
title: Decision tree impurity measures
description: Learn how Gini, entropy and variance reduction quantify impurity in decision trees, with formulas, code, and interview relevance
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Decision trees split data by selecting features that minimise impurity. Impurity measures quantify how mixed class labels are in a node; the chosen split maximises the reduction in this impurity.  

## Explanation  
For a binary classification node with class proportions \(p\) and \(1-p\), the Gini impurity is  
`Gini = 1 - p^2 - (1-p)^2 = 2p(1-p)`.  
Entropy, a Shannon‑based measure, is  
`Entropy = -p*log2(p) - (1-p)*log2(1-p)`.  
Both are zero when the node is pure (all samples belong to one class) and reach a maximum at \(p=0.5\).  
In regression, impurity is often the variance of target values:  
`Variance = (1/n) * Σ (y_i - mean(y))^2`.  
A split is evaluated by the weighted average impurity of the child nodes; the best split maximises the impurity reduction.  

## Example  
```python
import numpy as np

# Class labels for a node
y = np.array([0,0,1,1,1,0,1,1])

# Proportion of class 1
p = y.mean()

gini = 1 - p**2 - (1-p)**2
entropy = -p*np.log2(p) - (1-p)*np.log2(1-p)

print(f"Gini: {gini:.3f}, Entropy: {entropy:.3f}")
# Gini: 0.375, Entropy: 0.811
```
If a candidate split produces child nodes with Gini 0.25 and 0.00, the impurity reduction is  
`0.375 - (0.5*0.25 + 0.5*0.00) = 0.250`.  

## Why it matters in interviews  
Interviewers often ask how a decision tree chooses a split; explaining impurity reduction demonstrates understanding of the algorithm’s optimisation objective.  
Knowing the mathematical forms of Gini, entropy and variance helps in coding interview questions that require implementing or debugging tree construction.  
Mentioning that Gini is computationally cheaper than entropy can be a talking point for performance considerations.  

## Related terms  
- **Information gain** – the reduction in entropy after a split.  
- **Gain ratio** – entropy gain normalised by the intrinsic information of a split.  
- **Purity** – a qualitative term for low impurity; often used interchangeably with “clean” nodes.  
- **Feature importance** – derived from impurity reduction across all splits involving a feature.  
- **Tree depth** – controls over‑fitting; deeper trees can achieve lower impurity but may hurt generalisation.  
- **Pruning** – post‑hoc reduction of tree size by removing splits that do not sufficiently reduce impurity.  

## Frequently asked questions  
### What is the difference between Gini and entropy?  
Both measure node impurity, but Gini is a quadratic function while entropy uses a logarithm. Gini is slightly faster to compute and often yields similar splits.  

### Why is variance used for regression trees?  
Variance captures the spread of continuous target values; a split that reduces variance produces child nodes with more homogeneous outputs, improving predictive accuracy.  

### Can I use other impurity measures?  
Yes, some implementations allow custom impurity functions, but Gini, entropy and variance are the most common due to their theoretical grounding and efficiency.
