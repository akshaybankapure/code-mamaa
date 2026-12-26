---
title: SQL Aggregation Pipelines for Online Learning
description: Learn how to use SQL aggregation pipelines to compute real‑time statistics from streaming data that feed online learning models, with intuition, formulas...
track: sql-data
updated: 2026-12-22
review: flagged
---
What is it and why does it matter?  
SQL aggregation pipelines transform continuous event streams into concise, up‑to‑date feature summaries that online learning algorithms can consume without latency. By performing these calculations inside the database, you avoid costly data movement, keep feature freshness high, and simplify model‑in‑production architectures.

## Intuition  

Online learning updates model parameters after each new observation or a small batch, unlike batch training that retrains from scratch. The algorithm needs a set of sufficient statistics—means, variances, counts, quantiles—that can be updated incrementally. SQL’s `GROUP BY`, window functions, and CTEs provide exactly that: they let you maintain rolling aggregates (e.g., “average click‑through rate over the last hour”) as new rows arrive. Think of the pipeline as a series of “sliding windows” that slide forward with each incoming event, constantly emitting the latest aggregate values that become the model’s features.

## How it works  

1. **Ingest stream into a table** – most modern warehouses expose a “streaming” or “append‑only” table that receives events in near real time (e.g., Snowflake streams, BigQuery change‑data‑capture).  
2. **Define a time‑based partition** – use a column such as `event_ts` and `DATE_TRUNC('hour', event_ts)` to group events into logical windows.  
3. **Compute incremental aggregates** – for each window, maintain:  

   * `cnt = COUNT(*)` – number of events.  
   * `sum_x = SUM(metric)` – raw sum.  
   * `sum_x2 = SUM(metric * metric)` – sum of squares for variance.  
   * `min_x = MIN(metric)`, `max_x = MAX(metric)` – bounds.  

   These four values are sufficient to derive mean `mu = sum_x / cnt` and variance `var = (sum_x2 - (sum_x^2)/cnt) / (cnt - 1)`.  

4. **Use window functions for rolling updates** – `SUM(cnt) OVER (PARTITION BY key ORDER BY event_ts RANGE BETWEEN INTERVAL '5' MINUTE PRECEDING AND CURRENT ROW)` yields the count in the last five minutes for each key. The same pattern applies to `sum_x` and `sum_x2`.  

5. **Materialise as a feature view** – wrap the query in a view or a materialised table that downstream services query with a simple `SELECT * FROM feature_view WHERE key = ?`.  

6. **Feed the model** – the online learner (e.g., stochastic gradient descent) pulls the latest row, extracts the derived statistics, and performs a gradient step.  

**Key formulas (plain text)**  

* mean = sum_x / cnt  
* variance = (sum_x2 - (sum_x * sum_x) / cnt) / (cnt - 1)  
* exponential moving average (EMA) with decay α:  
  `ema_t = α * metric_t + (1 - α) * ema_{t-1}` – can be expressed with a recursive CTE.  

**Recursive CTE pattern for EMA**  

```sql
WITH RECURSIVE ema AS (
  SELECT
    event_ts,
    metric,
    metric AS ema_val
  FROM events
  WHERE event_ts = (SELECT MIN(event_ts) FROM events)

  UNION ALL

  SELECT
    e.event_ts,
    e.metric,
    0.2 * e.metric + 0.8 * ema.ema_val AS ema_val
  FROM events e
  JOIN ema ON e.event_ts = (
    SELECT MIN(event_ts) FROM events WHERE event_ts > ema.event_ts
  )
)
SELECT * FROM ema;
```  

The recursion updates the EMA each time a newer timestamp appears, keeping the computation O(1) per row.

## Worked example  

Suppose an e‑commerce site streams click events with columns `(user_id, product_id, event_ts, price)`. We want the average price and click count per product over the last 10 minutes, refreshed every minute.

```sql
-- 1. Stream table (append‑only)
CREATE TABLE clicks_stream (
  user_id   STRING,
  product_id STRING,
  event_ts  TIMESTAMP,
  price     FLOAT
);

-- 2. Feature view using window functions
CREATE OR REPLACE VIEW product_features_10m AS
SELECT
  product_id,
  COUNT(*)                                   AS click_cnt,
  SUM(price)                                 AS price_sum,
  SUM(price * price)                         AS price_sum_sq,
  AVG(price)                                 AS price_avg,
  (SUM(price * price) - POWER(SUM(price),2)/COUNT(*))
      / (COUNT(*) - 1)                        AS price_var
FROM clicks_stream
WHERE event_ts >= CURRENT_TIMESTAMP() - INTERVAL '10' MINUTE
GROUP BY product_id;
```

A Python snippet that pulls the view and performs one SGD update:

```python
import pandas as pd
import sqlalchemy as sa
import numpy as np

engine = sa.create_engine('snowflake://...')

# fetch latest features
df = pd.read_sql('SELECT * FROM product_features_10m', engine)

# simple linear model: price_avg predicts click probability
weights = np.array([0.0])          # initialise
lr = 0.01                          # learning rate

for _, row in df.iterrows():
    x = np.array([row['price_avg']])
    y = 1.0 if row['click_cnt'] > 0 else 0.0
    pred = 1 / (1 + np.exp(-np.dot(weights, x)))   # logistic
    grad = (pred - y) * x
    weights -= lr * grad

print('updated weight:', weights[0])
```

The view updates automatically as new rows land in `clicks_stream`; the Python loop therefore always works on the freshest statistics.

## When to use it and trade‑offs  

| Situation                              | Benefits of SQL aggregation pipeline                               | Drawbacks / Alternatives                                          |
|----------------------------------------|--------------------------------------------------------------------|-------------------------------------------------------------------|
| Low‑latency feature updates (< 1 s)    | Near‑real‑time materialised view, no external ETL.                 | May hit query‑engine limits; consider stream processing (Kafka). |
| High‑cardinality keys (millions)       | Partitioning & sharding can keep per‑key aggregates cheap.        | Requires careful table design; may need pre‑aggregation tables. |
| Complex non‑linear features (e.g., histograms) | Window functions can compute quantiles via `APPROX_PERCENTILE`.   | Approximation error; sometimes better in Python/NumPy.          |
| Model requires per‑event gradient (true online) | Incremental CTEs (EMA, recursive) keep O(1) state per key.        | Recursive CTEs can be slower on massive streams; use external cache. |
| Need auditability & reproducibility   | All calculations live in SQL, versioned with the schema.          | Limited to operations supported by the DB engine.                |

## Common mistakes  

* **Relying on `GROUP BY` without a time filter** – the query will scan the entire table each run, causing latency spikes. Always bound the window with a recent‑time predicate.  
* **Using `AVG` directly for variance** – `AVG(price*price) - AVG(price)^2` suffers from catastrophic cancellation for large values. Compute variance with `sum_x2` and `sum_x` as shown above.  
* **Neglecting null handling** – `COUNT(*)` includes null rows, but `SUM(metric)` skips them, leading to mismatched denominators. Use `COUNT(metric)` or coalesce nulls to zero.  
* **Assuming window functions are incremental** – most engines recompute the window on each query. Materialised views or incremental tables are needed for true O(1) updates.  
* **Over‑partitioning** – creating a partition per user or product can explode metadata size. Group low‑cardinality dimensions together or use hierarchical aggregation.  

## How interviewers test this  

* **Typical question** – “Explain how you would compute a rolling mean and variance for a streaming metric using only SQL.”  
  *Strong answer* – mention streaming table, time‑bounded `WHERE`, use of `SUM` and `SUM(x*x)` with a `COUNT`, derivation of mean/variance, and optionally a recursive CTE for EMA. Reference window‑function cheat sheet.  
* **Follow‑up** – “What are the limits of this approach in a high‑throughput system?” – discuss query latency, materialised view refresh costs, and when to offload to a stream processor.  
* **Design prompt** – “Design a feature store that serves online learning models with sub‑second latency using a relational warehouse.” – candidate should outline ingestion, partitioning, incremental aggregates, and a fallback cache.  
* **Debug scenario** – “Your model’s predictions have drifted; how would you detect it using SQL?” – answer should mention monitoring aggregate statistics (e.g., `AVG(prediction)` over time) and comparing to a baseline, linking to [SQL for model drift detection and data quality monitoring](/library/interview-questions/sql-for-model-drift-detection-and-data-quality-monitoring/).  

## Frequently asked questions  

### How does a materialised view differ from a regular view for online features?  
A materialised view stores the query result on disk and can be refreshed incrementally, giving deterministic latency. A regular view recomputes on each read, which may be too slow for sub‑second requirements.

### Can I compute quantiles in a rolling window with pure SQL?  
Yes, many warehouses expose `APPROX_PERCENTILE` or `PERCENTILE_CONT` as window functions. The result is an approximation but sufficient for many online learning features.

### What is the role of CTEs in incremental feature updates?  
CTEs let you stage intermediate aggregates (e.g., previous EMA) and reference them in the same statement, enabling recursive calculations without external state. See [Using CTEs for Incremental Feature Updates](/library/concepts/sql-ctes-incremental-features/).

### How do I handle late‑arriving events that belong to an earlier window?  
Implement a watermark strategy: keep a buffer period (e.g., 2 minutes) before finalising a window, or use a “re‑aggregation” job that updates past windows when late data arrives.

### Are window functions suitable for cross‑validation splits?  
They can generate time‑based folds by assigning row numbers within a partition, but for complex stratified splits a dedicated data‑science tool is usually clearer. Reference [SQL window functions for cross‑validation splits](/library/glossary/sql-window-functions-cross-validation/).  

---
