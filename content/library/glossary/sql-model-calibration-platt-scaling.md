---
title: SQL for model calibration and Platt scaling
description: Learn how to fit and apply Platt scaling calibration curves using SQL aggregation, with examples, interview relevance, and related terms.
track: sql-data
updated: 2026-12-15
review: passed
---
Platt scaling is a post‑processing technique that maps a model’s raw scores to calibrated probabilities by fitting a logistic regression to the scores and true labels. In SQL, this is achieved by aggregating score–label pairs, computing empirical hit rates per score bin, and fitting the logistic curve via a simple closed‑form or iterative approach.  

## Explanation  
Platt scaling assumes that the probability of class 1 given a score `s` can be modeled by a logistic function of `s`. The calibrated probability is  
`p(y=1|s) = 1 / (1 + exp(-(A * s + B)))`.  
The parameters `A` and `B` are estimated by maximum likelihood on a calibration set. In SQL, the calibration set is typically obtained by a `SELECT` that joins the model predictions with ground‑truth labels, then aggregates by score bins using window functions or `GROUP BY`. The likelihood can be maximised via a simple Newton–Raphson iteration implemented in a stored procedure or by approximating with a weighted logistic regression fit using `SUM` and `COUNT`.  

The key SQL operations are:  
- **Window functions** for cumulative counts (`COUNT(*) OVER (PARTITION BY bin ORDER BY score)`), useful for computing empirical probabilities per bin.  
- **Aggregations** (`AVG`, `SUM`) to compute mean scores and hit rates.  
- **CTEs** to stage intermediate results, enabling incremental calibration updates.  

## Example  
Suppose we have a table `preds` with columns `id`, `score`, `label`.  
```sql
WITH binned AS (
  SELECT
    id,
    score,
    label,
    NTILE(10) OVER (ORDER BY score) AS bin
  FROM preds
),
stats AS (
  SELECT
    bin,
    AVG(score) AS mean_score,
    SUM(label) / COUNT(*) AS hit_rate
  FROM binned
  GROUP BY bin
)
SELECT
  bin,
  mean_score,
  hit_rate,
  1.0 / (1.0 + EXP(-1.0 * (mean_score - 0.5))) AS calibrated_prob
FROM stats;
```
The `NTILE` function creates ten score bins; `hit_rate` is the empirical probability of `label = 1` in each bin. The final line applies a simple logistic transformation with fixed parameters for illustration. In practice, `A` and `B` would be estimated by fitting the logistic regression to `(mean_score, hit_rate)` pairs.  

## Why it matters in interviews  
Interviewers may ask how to calibrate a model without external libraries, testing knowledge of statistical concepts and SQL capabilities. Demonstrating Platt scaling via SQL shows mastery of aggregation, window functions, and iterative optimisation in a database context. It also illustrates how to keep calibration logic close to the data, reducing data movement and latency.  

## Related terms  
- **Isotonic regression** – non‑parametric calibration method that enforces monotonicity.  
- **Temperature scaling** – simpler calibration that scales logits by a single temperature parameter.  
- **Calibration curve** – plot of predicted probabilities vs. observed frequencies.  
- **Brier score** – metric for probability calibration.  
- **Logistic regression** – underlying model used in Platt scaling.  

## Frequently asked questions  
### What is the difference between Platt scaling and temperature scaling?  
Platt scaling fits a full logistic regression with two parameters `A` and `B`, allowing both slope and intercept adjustment. Temperature scaling fixes the intercept to zero and only scales the logits, making it simpler but less flexible.  

### Can Platt scaling be applied to multiclass models?  
Yes, by applying Platt scaling to each binary “one‑vs‑rest” decision or by fitting a multinomial logistic regression on the raw scores.  

### How do I avoid overfitting when calibrating with SQL?  
Use a held‑out calibration set separate from training and validation data, and consider cross‑validation or bootstrapping to estimate calibration uncertainty.
