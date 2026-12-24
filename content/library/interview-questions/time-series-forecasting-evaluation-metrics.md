---
title: Time‑series forecasting evaluation metrics
description: Learn interview‑ready explanations of MAE, RMSE, MAPE, their trade‑offs, and how to tie forecasting errors to business impact for senior ML roles.
track: ml-fundamentals
updated: 2026-12-24
review: passed
---
## What interviewers are looking for  

- Clear definitions of MAE, RMSE, and MAPE with correct formulas.  
- Understanding of when each metric is appropriate (scale, outliers, interpretability).  
- Ability to relate metric behaviour to business KPIs (stock‑out risk, inventory cost, SLA breach).  
- Awareness of pitfalls such as division by zero in MAPE, heteroscedasticity, and non‑stationarity.  
- Skills to diagnose poor scores (data leakage, seasonality mismatch, over‑fitting) and to choose alternative metrics.  
- Experience designing evaluation pipelines that combine statistical and business‑impact measures.  

## Interview questions and answers  

### 1. What is Mean Absolute Error (MAE) and how is it computed?  

**Answer:** MAE measures the average absolute difference between the forecast `ŷ_t` and the true value `y_t`. It is calculated as `MAE = (1/n) * Σ |y_t - ŷ_t|` for `t = 1 … n`. Because it uses the L1 norm, each error contributes linearly, making the metric robust to outliers and easy to interpret in the original units of the series.  

**Follow‑up:** How does MAE compare to RMSE in the presence of occasional large forecast errors?  

### 2. Define Root Mean Squared Error (RMSE) and explain its statistical motivation.  

**Answer:** RMSE is the square root of the mean of squared errors: `RMSE = sqrt( (1/n) * Σ (y_t - ŷ_t)^2 )`. Squaring emphasises larger deviations, so RMSE is more sensitive to outliers than MAE. It corresponds to the L2 norm and, **under the assumption of Gaussian error distribution with zero mean**, RMSE is the maximum‑likelihood estimator of the standard deviation of the residuals.  

**Follow‑up:** When would you prefer MAE over RMSE for a demand‑forecasting project?  

### 3. What is Mean Absolute Percentage Error (MAPE) and what are its limitations?  

**Answer:** MAPE expresses error as a percentage: `MAPE = (100/n) * Σ |(y_t - ŷ_t) / y_t|`. It is unit‑free, which aids communication with non‑technical stakeholders. However, it is undefined when any `y_t = 0`, inflates when `y_t` is very small, and treats over‑ and under‑predictions symmetrically even though business impact may differ.  

**Follow‑up:** Suggest an alternative metric that avoids division by zero while retaining a percentage interpretation.  

### 4. How would you choose between MAE, RMSE, and MAPE for a retail inventory forecasting model?  

**Answer:** I would start with MAE to gauge average absolute deviation in units of inventory, which maps directly to holding‑cost calculations. If the cost of large stock‑outs is disproportionately high, RMSE becomes useful because it penalises large errors more heavily. MAPE can be shown to executives for a high‑level view, but only after confirming that sales never hit zero; otherwise I would use a symmetric mean absolute percentage error (sMAPE) or weighted MAPE that caps the denominator.  

**Follow‑up:** How would you incorporate the cost of a stock‑out versus over‑stock into the evaluation?  

### 5. A model shows low MAE but high RMSE on a validation set. What could be causing this discrepancy?  

**Answer:** The low MAE indicates that most predictions are close to the true values, while the high RMSE suggests a few large errors dominate the squared term. This pattern often arises from occasional outliers, regime shifts, or data‑leakage that affect only a subset of timestamps. I would inspect residual plots, identify timestamps with extreme errors, and check for anomalies such as holidays, promotions, or sensor failures.  

**Follow‑up:** What steps would you take to mitigate the impact of those outliers?  

### 6. Explain how you would compute a business‑impact metric that combines forecast error with inventory holding cost.  

**Answer:** I would translate each forecast error into a monetary cost. For a given period, the cost = `holding_cost_per_unit * max(0, forecast - demand) + stockout_cost_per_unit * max(0, demand - forecast)`. Summing over all periods yields the total cost, which can be normalised by the number of periods to obtain an average cost per period. This metric directly reflects the trade‑off between over‑stock and under‑stock and is more actionable than pure statistical errors.  

**Follow‑up:** How could you use this cost metric during hyperparameter optimisation?  

### 7. In a rolling‑origin evaluation, why might RMSE increase as the horizon grows, and how would you report it?  

**Answer:** Forecast error typically grows with horizon because uncertainty accumulates and model assumptions (e.g., linear trend) become less reliable. In a rolling‑origin setup, I would compute RMSE for each horizon separately and present a horizon‑error curve. This visualises degradation and helps stakeholders decide an acceptable lead time. If the curve shows a sharp rise, I would consider hierarchical or hybrid models to improve long‑term stability.  

**Follow‑up:** What diagnostic plots would you examine to confirm that the increase is due to model bias rather than variance?  

### 8. How does heteroscedasticity affect the interpretation of MAE and RMSE, and what can you do about it?  

**Answer:** When error variance changes over time, both MAE and RMSE give a weighted view of periods with higher variance, potentially obscuring performance on low‑variance periods that may be business‑critical. To address this, I would compute a weighted MAE/RMSE where weights are inversely proportional to the variance estimate, or use a relative error measure such as `RMSE / mean(y)` (often called relative RMSE), which provides a scale‑free view analogous to the coefficient of variation. Additionally, modelling the variance explicitly with a probabilistic forecaster (e.g., quantile regression) provides interval forecasts that capture heteroscedasticity.  

**Follow‑up:** Which internal link could help you explain the bias‑variance trade‑off in this context?  

### 9. A colleague argues that MAPE is the best metric because “percentage errors are intuitive”. How would you challenge that claim?  

**Answer:** I would point out three technical issues: (1) MAPE is undefined for zero demand, which occurs frequently in sparse SKU data; (2) it over‑weights low‑volume periods, inflating the overall error; and (3) it treats over‑ and under‑predictions equally, ignoring asymmetric business costs. I would propose using sMAPE or a cost‑weighted percentage error that respects the business impact, and back the argument with a small experiment showing how MAPE ranking can mislead model selection.  

**Follow‑up:** Can you design a simple experiment to illustrate the mis‑ranking?  

### 10. Describe how you would integrate cross‑validation for time‑series when evaluating MAE, RMSE, and MAPE.  

**Answer:** I would use a rolling‑window (or expanding‑window) cross‑validation scheme that respects temporal ordering. For each split, the training set consists of observations up to time `t_k`, and the validation set is the next fixed horizon `h`. I would compute MAE, RMSE, and MAPE on each validation fold, then average across folds to obtain stable estimates. This approach avoids leakage and provides a realistic picture of out‑of‑sample performance across different seasons.  

**Follow‑up:** Which internal page explains the sliding‑window pattern that you just described?  

### 11. How can you combine statistical metrics with a business KPI in a single optimisation objective?  

**Answer:** One approach is to define a weighted loss: `L = α * RMSE_normalised + (1-α) * Cost_per_period`, where `Cost_per_period` is the monetary impact derived from over‑/under‑stock as described earlier. The weight `α` reflects the relative importance of statistical accuracy versus business cost. During hyperparameter tuning, I would minimise `L` using a grid or Bayesian optimisation, ensuring that the final model balances predictive fidelity with economic objectives.  

**Follow‑up:** What risk does this combined loss introduce, and how would you monitor it?  

### 12. Senior‑level: Propose a monitoring framework for a production forecasting service that flags metric drift.  

**Answer:** I would implement a real‑time dashboard that tracks MAE, RMSE, and a cost‑based metric on a sliding 7‑day window. Statistical process control limits (e.g., 3‑sigma bands) would be computed from a stable baseline period. If any metric exceeds its upper control limit, an alert triggers a diagnostic pipeline: (a) recompute residual distribution, (b) check for data‑schema changes, (c) run a drift detector on input features, and (d) optionally fall back to a simple naïve benchmark (e.g., last‑value). This layered approach separates model degradation from data issues and aligns alerts with business impact.  

**Follow‑up:** Which internal link could help you explain the bias‑variance trade‑off when diagnosing drift?  

## Red flags in answers  

- Stating that “lower MAE always means a better model” without acknowledging scale or business context.  
- Confusing RMSE with variance; claiming RMSE is the variance of the errors.  
- Ignoring the division‑by‑zero problem in MAPE or suggesting it works for all series.  
- Providing only one metric and refusing to discuss cost‑sensitive alternatives.  
- Claiming cross‑validation is unnecessary for time series because “the model sees the whole history”.  
- Suggesting to optimise solely on a statistical metric while the business KPI is revenue‑related.  
- Mentioning deep‑learning architectures without linking the choice of metric to model uncertainty.
