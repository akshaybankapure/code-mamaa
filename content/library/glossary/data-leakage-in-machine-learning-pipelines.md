---
title: Data leakage in machine‑learning pipelines
description: Learn how training‑test contamination breaks model evaluation, common pitfalls in feature engineering, and interview questions probing this knowledge
track: llm-genai
updated: 2026-12-15
review: passed
---
Data leakage occurs when information from the test set influences model training, producing overly optimistic performance estimates.  
## Explanation  
Data leakage is a form of bias that inflates evaluation metrics because the model has seen target‑related signals during training.  
Typical sources include:  
- **Feature leakage**: a feature derived from the target (e.g., using the future price to predict current price).  
- **Pre‑processing leakage**: fitting scalers or encoders on the full dataset before splitting.  
- **Target‑dependent sampling**: stratifying by a variable that correlates with the target but is not available at inference.  
Mathematically, if `X_train` and `X_test` are not independent, the expected error `E[(y - ŷ)^2]` is underestimated.  
## Example  
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.DataFrame({
    'feature': [1, 2, 3, 4, 5, 6],
    'target': [0, 0, 0, 1, 1, 1]
})
# Incorrect: fit scaler on all data
scaler = StandardScaler().fit(df[['feature']])
df['scaled'] = scaler.transform(df[['feature']])

X_train, X_test, y_train, y_test = train_test_split(
    df[['scaled']], df['target'], test_size=0.5, random_state=42)

model = LogisticRegression().fit(X_train, y_train)
print(accuracy_score(y_test, model.predict(X_test)))  # 1.0 (over‑optimistic)
```
Correcting the leakage: fit the scaler only on `X_train`.  
## Why it matters in interviews  
Interviewers ask about data leakage to assess a candidate’s understanding of proper pipeline design and evaluation.  
They may present a scenario and ask how to detect or prevent leakage, expecting discussion of cross‑validation, feature engineering hygiene, and pre‑processing isolation.  
## Related terms  
- **Overfitting** – model memorises training data, not a leak but related to poor generalisation.  
- **Cross‑validation** – technique to estimate performance while avoiding leakage.  
- **Feature selection bias** – selecting features based on test set performance.  
- **Target leakage** – a specific case where features directly encode the target.  
- **Data drift** – change in data distribution over time, distinct from leakage.  
## Frequently asked questions  
### What is a common source of data leakage in time‑series forecasting?  
Using future information, such as a lagged target or a rolling mean that includes future points, leaks future data into the training set.  
### How can I detect data leakage in a pipeline?  
Inspect feature construction steps, ensure all transformations are fit on training data only, and use cross‑validation to check for unrealistic performance spikes.  
### Why does leakage lead to inflated accuracy?  
Because the model benefits from information it would not have at inference time, the error on the test set is artificially low, masking true generalisation error.
