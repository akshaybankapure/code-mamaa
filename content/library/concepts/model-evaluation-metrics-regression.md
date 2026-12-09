---
title: Model evaluation metrics for regression
description: Learn the intuition, formulas, interpretation, and interview tips for regression metrics — MSE, RMSE, MAE, R² and adjusted R², with examples and pitfalls.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Regression models predict a continuous target, so we need quantitative ways to judge how close predictions are to reality. Metrics such as MSE, RMSE, MAE, R² and adjusted R² translate prediction errors into numbers that guide model selection, hyper‑parameter tuning, and communication with stakeholders.

## Intuition  

- **Mean Squared Error (MSE)** penalises larger errors more heavily because each residual is squared. Think of it as the average “energy” of the error vector.  
- **Root Mean Squared Error (RMSE)** brings the scale back to the original units of the target, making it directly comparable to the data range.  
- **Mean Absolute Error (MAE)** treats all deviations linearly; it reflects the typical absolute distance between prediction and truth and is robust to outliers compared with MSE.  
- **R² (coefficient of determination)** measures the proportion of variance in the target explained by the model. An R² of 0.7 means the model accounts for 70 % of the variability that a naïve constant‑mean predictor would leave unexplained.  
- **Adjusted R²** corrects R² for the number of predictors, preventing artificial inflation when irrelevant features are added.  

These metrics together answer two complementary questions: *How large are the typical errors?* (MSE, RMSE, MAE) and *How much of the signal does the model capture?* (R², adjusted R²).  

## How it works  

1. **Collect residuals**  
   For each observation *i*, compute the residual `e_i = y_i - ŷ_i`, where `y_i` is the true value and `ŷ_i` the model prediction.  

2. **Mean Squared Error**  
   `MSE = (1/n) * Σ e_i^2`  

3. **Root Mean Squared Error**  
   `RMSE = sqrt(MSE)` – simply the square‑root of the previous step, restoring the original unit.  

4. **Mean Absolute Error**  
   `MAE = (1/n) * Σ |e_i|` – average absolute deviation.  

5. **Total Sum of Squares (SST)** – variance of the target around its mean:  
   `SST = Σ (y_i - ȳ)^2` where `ȳ = (1/n) Σ y_i`.  

6. **Residual Sum of Squares (SSR)** – sum of squared residuals (the numerator of MSE before dividing by *n*):  
   `SSR = Σ e_i^2`.  

7. **R²**  
   `R2 = 1 - SSR / SST`.  
   If the model predicts the mean for every case, SSR = SST and R² = 0. Perfect predictions give SSR = 0 and R² = 1.  

8. **Adjusted R²**  
   `AdjR2 = 1 - (1 - R2) * (n - 1) / (n - p - 1)`  
   where *p* is the number of predictors (excluding the intercept). This penalises extra predictors that do not reduce SSR enough.  

All calculations assume the same dataset is used for both fitting and evaluation; in practice you compute these on a held‑out validation or test set, or via cross‑validation ([cross‑validation strategies](/library/concepts/cross-validation-strategies/)).  

## Worked example  

Suppose we have five observations of house prices (in £ 000) and a simple linear model that predicts the following values:

| i | y (true) | ŷ (pred) |
|---|----------|----------|
| 1 | 250      | 240 |
| 2 | 300      | 310 |
| 3 | 150      | 160 |
| 4 | 400      | 380 |
| 5 | 350      | 360 |

```python
import numpy as np

y = np.array([250, 300, 150, 400, 350])
y_pred = np.array([240, 310, 160, 380, 360])

residuals = y - y_pred
mse = np.mean(residuals ** 2)          # (10² + (-10)² + (-10)² + 20² + (-10)²) / 5 = 160
rmse = np.sqrt(mse)                    # sqrt(160) ≈ 12.6
mae = np.mean(np.abs(residuals))       # (|10| + |‑10| + |‑10| + |20| + |‑10|) / 5 = 12

sst = np.sum((y - y.mean()) ** 2)      # 37 000
ssr = np.sum(residuals ** 2)           # 800
r2 = 1 - ssr / sst                      # ≈ 0.978
n, p = len(y), 1                       # one predictor in this toy example
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)  # ≈ 0.971

print(f"MSE={mse:.1f}, RMSE={rmse:.1f}, MAE={mae:.1f}")
print(f"R2={r2:.3f}, Adjusted R2={adj_r2:.3f}")
```

Output  

```
MSE=160.0, RMSE=12.6, MAE=12.0
R2=0.978, Adjusted R2=0.971
```

Interpretation: on average the model is off by about £ 13 k (RMSE) or £ 12 k (MAE). The model explains roughly 98 % of the variance in prices; after adjusting for the single predictor the explanatory power drops only slightly, indicating the predictor is genuinely useful.  

## When to use it and trade‑offs  

| Metric | Sensitive to outliers? | Unit | Good for … | Caution |
|--------|------------------------|------|------------|---------|
| MSE / RMSE | High (squared term) | Same as target (RMSE) | Optimising models trained with gradient descent (loss aligns) | Can be dominated by a few large errors |
| MAE | Low | Same as target | Interpretable error magnitude, robust to outliers | Not differentiable at zero; less common as training loss |
| R² | Low (depends on variance) | Unit‑less (0‑1) | Comparing explanatory power across models on same data | Can be misleading with non‑linear models or when data variance is tiny |
| Adjusted R² | Low | Unit‑less | Model selection when adding predictors | Requires correct count of predictors; not useful for non‑linear feature expansions without explicit parameter count |

Choose MAE when stakeholders care about typical absolute deviation and the data contain outliers. Use RMSE when the learning algorithm minimises squared loss and you want an error measure in the original scale. R² and adjusted R² are valuable for communicating how much of the problem’s variability the model captures, especially in reporting or when comparing linear models.  

## Common mistakes  

1. **Reporting training‑set metrics only** – they dramatically over‑estimate performance; always evaluate on unseen data or via cross‑validation.  
2. **Confusing RMSE with standard deviation of residuals** – RMSE is the square root of the *mean* squared error, not the *sample* standard deviation (the divisor differs).  
3. **Interpreting a negative R² as “bad”** – a negative value simply means the model is worse than predicting the mean; it can happen with very poor fits or when the validation set has a different distribution.  
4. **Using R² for non‑linear models without checking assumptions** – R² does not penalise model complexity; a high R² can coexist with severe over‑fitting. Adjusted R² mitigates this but still assumes a linear‑in‑parameters framework.  
5. **Omitting the intercept in adjusted R² formula** – forgetting the “‑1” in the denominator leads to inflated adjusted R².  

## How interviewers test this  

*Typical question*: “Explain MSE, RMSE, MAE, R² and adjusted R². When would you prefer each?”  
A strong answer: define each metric, give the formula, discuss unit and outlier sensitivity, and finish with a short scenario (e.g., “For a house‑price model I’d look at RMSE for optimisation, MAE for stakeholder communication, and adjusted R² to decide whether adding a new feature is worthwhile”).  

*Follow‑up probes*:  
- “How does the choice of metric affect hyper‑parameter tuning?” – link to [gradient descent variants and convergence](/library/concepts/gradient-descent-variants-convergence/) and note that squared‑error loss aligns with MSE/RMSE.  
- “What happens to R² if you add a useless predictor?” – expect discussion of adjusted R² penalty.  
- “Can R² be negative? What does that tell you?” – answer about performance worse than the mean baseline.  

Interviewers may also ask you to compute a metric by hand on a tiny dataset, or to critique a reported R² without seeing the data distribution.  

## Frequently asked questions  

### How does scaling the target affect these metrics?  
Scaling multiplies MAE and RMSE by the same factor, while R² remains unchanged because it is a ratio of variances.  

### When is MAE preferable to RMSE for model selection?  
When the cost of large errors is not disproportionately higher than small errors, or when the dataset contains outliers that would otherwise dominate RMSE.  

### Why is adjusted R² needed if we already have R²?  
R² never decreases when you add predictors, even if they carry no information. Adjusted R² introduces a penalty based on the number of predictors, helping to detect over‑parameterisation.  

### Can I use R² for time‑series forecasting?  
Yes, but only if the series is stationary and the variance is meaningful; otherwise consider time‑series‑specific scores such as MAPE or the metrics discussed in [time‑series forecasting evaluation metrics](/library/interview-questions/time-series-forecasting-evaluation-metrics/).  

### Does a higher R² always mean a better model?  
Not necessarily. A high R² on training data can coexist with poor generalisation. Always corroborate with out‑of‑sample error (RMSE/MAE) and consider model complexity.  

### How do these metrics relate to the bias‑variance trade‑off?  
MSE decomposes into bias² + variance + irreducible error. Reducing bias (e.g., adding features) often raises variance, which may lower R² on validation data. See the [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/) for details.
