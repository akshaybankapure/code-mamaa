---
title: Loss functions for regression
description: Learn the key regression loss functions—MSE, MAE, Huber—how they differ, when to use each, and interview scenarios that test understanding
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Loss functions for regression quantify the error between predicted and true values. They drive optimisation and influence model behaviour.  

## Explanation  
Mean Squared Error (MSE) is the average of squared residuals:  
`MSE = (1/n) * Σ (y_i - ŷ_i)^2`.  
It penalises large errors heavily, making models sensitive to outliers.  

Mean Absolute Error (MAE) averages absolute residuals:  
`MAE = (1/n) * Σ |y_i - ŷ_i|`.  
It is more robust to outliers but has a non‑differentiable point at zero, which can affect gradient‑based optimisation.  

Huber loss blends MSE and MAE:  
`Lδ = (1/n) * Σ ( 0.5 * (y_i - ŷ_i)^2  if |y_i - ŷ_i| ≤ δ;  δ * (|y_i - ŷ_i| - 0.5*δ)  otherwise )`.  
For residuals within a threshold δ it behaves like MSE; beyond δ it behaves like MAE, offering robustness with smooth gradients.  

## Example  
```python
import numpy as np
y_true = np.array([3, -0.5, 2, 7])
y_pred = np.array([2.5, 0.0, 2, 8])

mse = np.mean((y_true - y_pred)**2)   # 0.375
mae = np.mean(np.abs(y_true - y_pred))  # 0.5
huber = np.mean(np.where(np.abs(y_true - y_pred) <= 1,
                         0.5*(y_true - y_pred)**2,
                         1*(np.abs(y_true - y_pred)-0.5)))  # 0.1875
```
The losses differ: MSE = 0.375, MAE = 0.5, Huber = 0.1875. With larger outliers, MSE would rise sharply while MAE and Huber would remain moderate.  

## Why it matters in interviews  
Interviewers often ask which loss to choose for a given problem, expecting an explanation of sensitivity to outliers, differentiability, and impact on optimisation.  
They may present a dataset with extreme values and ask you to justify a loss choice or to derive the gradient of Huber loss.  
Demonstrating knowledge of these trade‑offs shows understanding of model training dynamics and practical deployment concerns.  

## Related terms  
- **Root Mean Squared Error (RMSE)** – square root of MSE, same units as target.  
- **Log‑Cosh loss** – smooth alternative to MAE, behaves like MSE near zero.  
- **Quantile loss** – used for predicting conditional quantiles.  
- **Least Absolute Deviations (LAD)** – optimisation equivalent to MAE.  
- **Robust regression** – techniques that reduce influence of outliers.  

## Frequently asked questions  
### Why is MSE preferred in deep learning?  
Because its gradient is continuous everywhere and proportional to the error, enabling stable gradient descent updates.  

### When would you use MAE over MSE?  
When the data contain outliers or when you want a loss that is linear in the residuals, reducing the impact of extreme errors.  

### How does Huber loss affect training speed?  
It maintains smooth gradients like MSE for small errors, allowing efficient optimisation, while clipping large errors to avoid exploding gradients.
