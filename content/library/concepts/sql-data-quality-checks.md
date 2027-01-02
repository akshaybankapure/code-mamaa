---
title: Data Quality Checks in SQL for ML
description: Learn how to use SQL to spot missing values, outliers and distribution shifts, with patterns, formulas, examples and interview tips.
track: sql-data
updated: 2026-12-22
review: flagged
---
Data quality checks in SQL are systematic queries that surface gaps, anomalies and drift in raw tables before those columns become model features. Running them early prevents garbage‑in‑garbage‑out, reduces downstream debugging, and gives a quantitative baseline for monitoring data pipelines.

## Intuition  

A machine‑learning model assumes that the training distribution reflects what it will see in production. If a column contains many NULLs, extreme values, or a sudden change in its statistical profile, the model may learn spurious patterns or fail when deployed. SQL is the natural place to perform these checks because the source data lives in relational tables, and SQL can compute aggregates, percentiles and windowed statistics without moving data to a separate analytics environment. The goal is to turn a raw table into a *quality report* that answers three questions:

1. **Completeness** – Are required fields populated?  
2. **Validity** – Do numeric columns stay within plausible bounds?  
3. **Stability** – Has the distribution of a column shifted compared with a reference period?

By expressing each question as a reusable query (often a CTE), engineers can embed the report in CI pipelines, schedule it with a job scheduler, or attach alerts when thresholds are breached.

## How it works  

The mechanics rely on three SQL primitives:

| Primitive | Typical use | Key formula (plain text) |
|-----------|-------------|--------------------------|
| `COUNT(*)` and `COUNT(col)` | Detect missing values | missing_rate = (COUNT(*) - COUNT(col)) / COUNT(*) |
| `PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY col)` (or `APPROX_PERCENTILE`) | Compute median, quartiles for outlier fences | iqr = q3 - q1; lower_fence = q1 - 1.5 * iqr; upper_fence = q3 + 1.5 * iqr |
| Window functions (`AVG() OVER (PARTITION BY period)`) | Compare current period to historical baseline | drift = (current_mean - historic_mean) / historic_std |

A typical quality‑check pipeline follows these steps:

1. **Define the reference window** – e.g. the last 30 days for a rolling baseline.  
2. **Compute baseline statistics** – mean, std, median, IQR for each numeric column, and distinct count for categorical columns.  
3. **Compute current statistics** – same metrics over the most recent batch (today, last hour, etc.).  
4. **Derive alerts** – flag a column if any of the following holds:  
   * missing_rate > `missing_threshold` (commonly 0.05)  
   * any value < `lower_fence` or > `upper_fence` (outlier rule)  
   * absolute drift > `drift_threshold` (e.g. 2 standard deviations)  

SQL snippets often use CTEs to keep the logic readable:

```sql
WITH
baseline AS (
  SELECT
    AVG(price)   AS mean_price,
    STDDEV(price) AS std_price,
    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY price) AS q1,
    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY price) AS q3
  FROM sales
  WHERE sale_date BETWEEN DATEADD(day, -30, CURRENT_DATE) AND CURRENT_DATE
),
current AS (
  SELECT
    COUNT(*)                AS n_rows,
    COUNT(price)            AS n_present,
    AVG(price)              AS cur_mean,
    STDDEV(price)           AS cur_std,
    MIN(price)              AS cur_min,
    MAX(price)              AS cur_max
  FROM sales
  WHERE sale_date = CURRENT_DATE
)
SELECT
  (current.n_rows - current.n_present) / NULLIF(current.n_rows,0) AS missing_rate,
  baseline.mean_price,
  current.cur_mean,
  (current.cur_mean - baseline.mean_price) / NULLIF(baseline.std_price,0) AS mean_drift,
  baseline.q1 - 1.5 * (baseline.q3 - baseline.q1) AS lower_fence,
  baseline.q3 + 1.5 * (baseline.q3 - baseline.q1) AS upper_fence
FROM baseline, current;
```

*Missing values* are captured by the ratio of rows where `price` is NULL.  
*Outliers* use the classic Tukey fence derived from the baseline IQR.  
*Distribution shift* is expressed as a standardized difference between current and baseline means.

For categorical columns, a chi‑square test can be approximated with counts, but a simpler heuristic is to flag a category whose relative frequency changes by more than a fixed percentage.

## Worked example  

Assume a `users` table with columns `user_id`, `signup_date`, `age`, `country`, `last_login`. We want to verify data for the most recent day.

```python
import pandas as pd
import numpy as np
import sqlite3

# Mock data
np.random.seed(0)
df = pd.DataFrame({
    "user_id": range(1, 1001),
    "signup_date": pd.date_range("2023-01-01", periods=1000, freq="D"),
    "age": np.random.choice([np.nan] + list(range(18, 70)), 1000, p=[0.02]+[0.98/52]*52),
    "country": np.random.choice(["US","CA","GB","FR","DE"], 1000),
    "last_login": pd.date_range("2023-04-01", periods=1000, freq="H")
})
# Inject outliers
df.loc[::200, "age"] = 150   # unrealistic ages
conn = sqlite3.connect(":memory:")
df.to_sql("users", conn, index=False, if_exists="replace")

# SQL quality check
sql = """
WITH
baseline AS (
  SELECT
    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY age) AS q1,
    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY age) AS q3,
    AVG(age) AS mean_age,
    STDDEV(age) AS std_age
  FROM users
  WHERE signup_date < DATE('now', '-30 day')
),
current AS (
  SELECT
    COUNT(*) AS n,
    COUNT(age) AS n_present,
    AVG(age) AS cur_mean,
    MIN(age) AS cur_min,
    MAX(age) AS cur_max
  FROM users
  WHERE signup_date = DATE('now')
)
SELECT
  (n - n_present) * 1.0 / n AS missing_rate,
  cur_min, cur_max,
  q1 - 1.5 * (q3 - q1) AS lower_fence,
  q3 + 1.5 * (q3 - q1) AS upper_fence,
  (cur_mean - mean_age) / std_age AS mean_drift
FROM baseline, current;
"""
print(pd.read_sql_query(sql, conn))
```

The output might be:

```
   missing_rate  cur_min  cur_max  lower_fence  upper_fence  mean_drift
0          0.02       18      150          22.0        62.0        0.35
```

Interpretation:

* 2 % of rows have a missing `age` – acceptable if the threshold is 5 %.  
* `cur_max` = 150 exceeds the upper fence of 62, so those rows are outliers.  
* `mean_drift` of 0.35 σ is modest; a drift > 2 σ would trigger an alert.

The same pattern can be applied to `country` using `COUNT(*) GROUP BY country` and comparing percentages across periods.

## When to use it and trade‑offs  

| Scenario | Recommended pattern | Pros | Cons |
|----------|---------------------|------|------|
| Small tables (< 1 M rows) | Simple aggregates in a single query | Easy to read, low latency | May lock tables if run during peak traffic |
| Large fact tables | Pre‑aggregate into a materialised view or use window functions with partitioning | Scales, reuses existing partitions | Requires extra storage and refresh logic |
| Real‑time feature serving | Incremental CTEs that only scan the newest partition | Near‑zero latency for drift detection | Complexity grows with many features |
| Highly skewed categorical data | Frequency tables + percentage change thresholds | Detects subtle label drift | Chi‑square tests are more statistically rigorous but heavier |

Choose the simplest approach that meets latency and accuracy requirements; over‑engineering the checks can delay model releases.

## Common mistakes  

* **Hard‑coding dates** – using a fixed literal like `'2023-01-01'` makes the query stale. Use relative functions (`CURRENT_DATE`, `DATEADD`).  
* **Ignoring NULL propagation** – aggregate functions skip NULLs, so `AVG(col)` on a column with many NULLs can give a misleadingly high mean. Always compute `COUNT(col)` alongside.  
* **Applying outlier fences on already filtered data** – if the baseline period contains outliers, the IQR widens and the fence becomes ineffective. Clean the baseline first.  
* **Using `SELECT *` in CTEs** – pulls unnecessary columns, increasing I/O and memory usage. Project only the columns needed for the check.  
* **Setting thresholds arbitrarily** – thresholds should be based on domain knowledge or historical variance; a universal 5 % missing‑value rule may be too strict for optional fields.

## How interviewers test this  

* **Typical question**: “Explain how you would verify data quality in a SQL pipeline before training a model.”  
  *Strong answer*: Outline completeness, validity, and stability checks; mention CTEs, window functions, and threshold‑based alerts; reference a concrete query; discuss automation in CI.  
* **Follow‑up**: “What if the table is 500 GB and you cannot scan the whole thing each day?” – Expect discussion of partition pruning, materialised aggregates, and incremental CTEs.  
* **Scenario**: “You notice a sudden rise in missing values for a key feature. How do you investigate?” – Look for a query that isolates rows with NULL, joins to audit tables, and checks recent ETL logs.  
* **Performance probe**: “How would you avoid locking the source table while running quality checks?” – Answer with read‑only replicas, snapshot isolation, or using `WITH (NOLOCK)`‑style hints where supported.  

Interviewers may also ask you to write a short SQL snippet on a whiteboard; practice the CTE pattern and the Tukey fence formula.

## Frequently asked questions  

### How do I choose the reference window for drift detection?  
Pick a period that reflects the stable operating regime of your system—often 30 days for daily pipelines or the last 3 months for seasonal data. The window should be long enough to capture variability but short enough to react to genuine changes.

### Can I use approximate percentiles for large tables?  
Yes. Functions like `APPROX_PERCENTILE` (or `TDigest`) trade a small error for orders‑of‑magnitude speed, which is acceptable for outlier fences where exact cut‑offs are not critical.

### What if a column is categorical with hundreds of levels?  
Aggregate counts per level, then compute the *relative frequency change* for the top‑k levels (e.g., those covering 95 % of the mass). Flag any level whose frequency shift exceeds a set percentage, such as 20 %.

### Should I store the quality‑check results back in the database?  
Storing a daily snapshot in a `data_quality_log` table enables trend analysis and alert history. Include columns for metric name, value, threshold, and pass/fail flag.

### How does this relate to model‑drift monitoring?  
Data‑drift checks are the first line of defence; they feed into higher‑level model‑drift dashboards that compare model predictions to actual outcomes. Consistent data‑quality alerts often precede a drop in model performance.  

---  

By embedding these SQL patterns into the data ingestion layer, engineers obtain a reproducible, low‑latency safety net that catches missing values, outliers and distribution shifts before they corrupt downstream ML models.
