---
title: Information‑theoretic feature selection
description: Learn how mutual information quantifies feature relevance, how mRMR balances relevance and redundancy, and why these concepts matter for ML interviews
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Information‑theoretic feature selection uses entropy‑based measures to rank predictors. Mutual information (MI) quantifies the reduction in uncertainty about the target when a feature is known. Minimum Redundancy Maximum Relevance (mRMR) extends MI by selecting features that are highly relevant to the target while being minimally redundant with already chosen features.  

## Explanation  
Mutual information between a discrete feature `X` and target `Y` is  
`MI(X;Y) = Σ_{x,y} p(x,y) log (p(x,y) / (p(x)p(y)))`.  
For continuous variables, a kernel density estimate or discretisation is used.  
mRMR optimises the criterion  
`max_S [ (1/|S|) Σ_{x_i∈S} MI(x_i;Y) - (1/|S|^2) Σ_{i≠j,\,x_i,x_j∈S} MI(x_i;x_j) ]`.  
The first term encourages relevance; the second penalises redundancy.  

## Example  
Suppose a binary classification dataset with three features.  
```python
import numpy as np
from sklearn.feature_selection import mutual_info_classif

X = np.array([[0,1,0],
              [1,0,1],
              [0,1,1],
              [1,0,0]])
y = np.array([0,1,0,1])

mi = mutual_info_classif(X, y, discrete_features=True)
print(mi)  # [1.0, 1.0, 0.0]
```
Feature 1 and Feature 2 both have MI = 1.0, the highest relevance.  
If we also compute pairwise MI among features, we see MI(1,3)=0.0, so selecting both 1 and 3 would not add redundancy. mRMR would rank either Feature 1 or Feature 2 first, then either 1 or 3, depending on the redundancy term.  

## Why it matters in interviews  
Interviewers test understanding of feature selection beyond correlation. Demonstrating how MI captures non‑linear relationships and how mRMR balances relevance and redundancy shows depth in statistical reasoning and practical pipeline design.  

## Related terms  
- **Entropy** – measure of uncertainty in a single variable.  
- **Conditional entropy** – uncertainty of `Y` given `X`.  
- **Kullback‑Leibler divergence** – asymmetric distance between distributions.  
- **Feature importance** – model‑based ranking, often post‑hoc.  
- **Stability selection** – bootstrapped feature selection to assess robustness.  

### Frequently asked questions  
#### What is the difference between MI and correlation?  
MI captures any dependence, linear or non‑linear, while correlation only measures linear association.  

#### How does mRMR handle continuous features?  
Continuous variables are discretised or estimated via kernel density before computing MI, ensuring comparable scales.  

#### Can mRMR be used with tree‑based models?  
Yes, mRMR is model‑agnostic; it can precede any learning algorithm, including random forests or gradient boosting.
