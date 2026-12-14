---
title: Time‑series cross‑validation techniques
description: Learn how rolling‑origin and expanding‑window cross‑validation handle non‑stationary time‑series, with formulas, code, interview relevance, and related concepts
track: stats-experimentation
updated: 2026-12-14
review: flagged
---
Time‑series cross‑validation techniques such as rolling‑origin and expanding‑window CV are sequential validation schemes that respect temporal ordering, preventing leakage from future data into training. They are essential for evaluating models on non‑stationary streams where the data distribution evolves over time.  

## Explanation  
Rolling‑origin CV splits the series into a fixed‑size training window that slides forward. For each fold *k*, the training set is `X[0:train_k]` and the validation set is `X[train_k:train_k+val]`. The window size can be constant or grow slowly.  

Expanding‑window CV keeps the earliest data fixed and expands the training set with every new fold: `train_k = X[0:train_k]` grows, while `val_k = X[train_k:train_k+val]` remains the same size. This mirrors real‑world deployment where all past data is available for retraining.  

Both methods maintain chronological integrity, but rolling‑origin provides a more realistic estimate of future performance when the model is retrained periodically, whereas expanding‑window assumes a single training phase that accumulates all past observations.  

## Example  
```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

ts = np.arange(100)  # synthetic non‑stationary series
model = LinearRegression()

# rolling‑origin: window size 20, step 5
for start in range(0, 60, 5):
    train, val = ts[start:start+20], ts[start+20:start+25]
    model.fit(train.reshape(-1,1), train)
    pred = model.predict(val.reshape(-1,1))
    print('RMSE', mean_squared_error(val, pred, squared=False))
```
The loop trains on a sliding window and evaluates on the next 5 points, ensuring no future data leaks.  

## Why it matters in interviews  
Interviewers test your understanding of temporal leakage and model evaluation under non‑stationarity. Demonstrating knowledge of rolling‑origin vs. expanding‑window shows you can design realistic validation pipelines and interpret results correctly. It also signals awareness of concepts like [statistical significance testing in model comparison](/library/concepts/statistical-significance-testing-model-comparison/) and [bootstrapping confidence intervals for AUC](/library/concepts/bootstrapping-confidence-intervals-auc/).  

## Related terms  
- **Time‑series stationarity** – property that statistical moments do not change over time.  
- **K‑fold CV** – random splits that ignore temporal order.  
- **Nested cross‑validation** – outer loop for model assessment, inner loop for hyperparameter tuning.  
- **Monte‑Carlo simulation for expected error estimation** – random resampling of time windows.  
- **Permutation tests for performance evaluation** – assess significance of performance differences.  

## Frequently asked questions  
### What is the difference between rolling‑origin and expanding‑window CV?  
Rolling‑origin keeps the training window size constant while moving forward; expanding‑window grows the training set with each fold.  

### When should I use expanding‑window CV?  
Use it when the model is retrained only once with all available data, such as batch updates, and you want to capture cumulative learning.  

### Can I combine rolling‑origin with nested CV?  
Yes, the outer loop can be rolling‑origin and the inner loop can perform hyperparameter tuning, but be careful to avoid data leakage across folds.
