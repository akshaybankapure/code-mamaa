---
title: Using Window Functions for Time‑Series Feature Extraction
description: Master interview‑ready SQL window‑function techniques for lag, rolling and cumulative time‑series feature creation, with model answers, follow‑ups and...
track: sql-data
updated: 2026-12-29
review: flagged
---
Applying window functions to time‑series data is a common focus for data‑engineer, ML‑engineer and senior data‑scientist interviews. Candidates may be asked to write queries, debug edge cases, or design scalable feature pipelines. Use this page to rehearse concise answers, anticipate deeper probes, and spot pitfalls that interviewers watch for.

## What interviewers are looking for
- Clear definition of `PARTITION BY` and `ORDER BY` semantics in a window.
- Ability to translate a lag/rolling requirement into correct `LAG`, `LEAD`, `SUM OVER`, `AVG OVER`, etc.
- Understanding of frame specifications (`ROWS BETWEEN`, `RANGE BETWEEN`) and their impact on performance.
- Correct handling of missing timestamps, irregular intervals, and out‑of‑order data.
- Design thinking for incremental updates using CTEs or materialised views.
- Awareness of scalability concerns (partitioning, sharding) and data‑quality checks.

## Interview questions and answers

### 1. What does a SQL window function compute, and how does it differ from a regular aggregate?
A window function evaluates an expression over a set of rows that are related to the current row, defined by `PARTITION BY` and `ORDER BY`. Unlike a plain aggregate, it does not collapse rows; each input row produces an output row, preserving the original granularity. This allows calculations such as running totals or lagged values without a `GROUP BY`.  
**Follow-up:** How would you convert a window‑based running total into a grouped aggregate if the downstream model requires one row per entity per day?

### 2. Write a query that adds a 7‑day rolling average of `sales` for each `store_id`, ordered by `sale_date`.
```sql
SELECT
    store_id,
    sale_date,
    sales,
    AVG(sales) OVER (
        PARTITION BY store_id
        ORDER BY sale_date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS sales_7d_avg
FROM sales_daily;
```
The `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` frame creates a window of the current row plus the six prior rows, yielding a 7‑day average.  
**Follow-up:** How would you modify the query to handle gaps in `sale_date` where some days are missing?

### 3. Explain the difference between `ROWS BETWEEN` and `RANGE BETWEEN` in a time‑series context.
`ROWS BETWEEN` counts a fixed number of physical rows, regardless of the actual timestamp values. `RANGE BETWEEN` operates on the logical value of the ordering column, so `RANGE BETWEEN INTERVAL '6 DAY' PRECEDING AND CURRENT ROW` includes all rows whose timestamp falls within six days of the current row. `RANGE` is useful when data have irregular spacing, but it may be slower because the engine must evaluate the interval condition.  
**Follow-up:** Which clause would you prefer for a high‑frequency sensor stream and why?

### 4. How can you compute a cumulative sum that resets at the start of each month?
```sql
SELECT
    *,
    SUM(value) OVER (
        PARTITION BY store_id, DATE_TRUNC('month', ts)
        ORDER BY ts
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS month_cum_sum
FROM events;
```
Partitioning by both `store_id` and the month derived from `ts` ensures the running total restarts for each month.  
**Follow-up:** What index strategy would you recommend to make this query performant on a table with billions of rows?

### 5. A dataset contains irregular timestamps and occasional duplicate rows. How would you create a lag‑1 feature that safely handles these issues?
First, deduplicate using `ROW_NUMBER()` in a CTE, then apply `LAG` with `IGNORE NULLS` (or a `CASE` fallback). Example:
```sql
WITH uniq AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY id ORDER BY ts) AS rn
    FROM raw_events
)
SELECT
    id,
    ts,
    value,
    LAG(value) OVER (PARTITION BY id ORDER BY ts
                     ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) AS lag_1
FROM uniq
WHERE rn = 1;
```
`ROW_NUMBER` removes duplicates, and the explicit frame guarantees a single preceding row.  
**Follow-up:** How would you adapt this for a “last known value” imputation instead of a simple lag?

### 6. Demonstrate how to use a CTE to generate daily features incrementally for a streaming pipeline.
```sql
WITH latest AS (
    SELECT MAX(processed_date) AS last_date
    FROM daily_features
),
new_data AS (
    SELECT *
    FROM raw_events
    WHERE event_date > (SELECT last_date FROM latest)
)
INSERT INTO daily_features
SELECT
    store_id,
    event_date,
    SUM(sales) OVER (PARTITION BY store_id ORDER BY event_date
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_sales
FROM new_data;
```
The first CTE finds the most recent date already materialised; the second pulls only newer rows, enabling incremental computation. See [Using CTEs for Incremental Feature Updates](/library/concepts/sql-ctes-incremental-features/).  
**Follow-up:** What mechanisms would you put in place to guarantee exactly‑once semantics if the pipeline restarts?

### 7. Explain how window functions can be used to create time‑based cross‑validation folds.
You can assign each row to a fold using `NTILE` over an ordered timestamp, then ensure temporal ordering by selecting only earlier folds for training. Example:
```sql
SELECT *,
       NTILE(5) OVER (ORDER BY ts) AS fold_id
FROM observations;
```
During model training, fold 5 serves as the hold‑out set, folds 1‑4 as training, preserving causality. This technique is described in [SQL window functions for cross‑validation splits](/library/glossary/sql-window-functions-cross-validation/).  
**Follow-up:** How would you modify the approach for a rolling‑origin evaluation where each fold expands the training window?

### 8. A senior engineer asks you to optimise a rolling‑median calculation. What alternatives would you propose?
Standard SQL lacks a built‑in median window, so a common approach is to use `PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value) OVER (...)`, but it can be expensive. Alternatives include:
- Pre‑aggregating into fixed‑size buckets and approximating median with `APPROX_PERCENTILE`.
- Maintaining a materialised view that stores sorted arrays per partition and updates incrementally.
- Offloading to a Python UDF or Spark if the dataset is massive.
Choosing depends on latency requirements and data volume.  
**Follow-up:** Which option would you pick for an online‑learning scenario with sub‑second latency?

### 9. How do you handle daylight‑saving transitions when computing a 24‑hour lag feature?
Store timestamps in UTC to avoid ambiguous local times. Compute the lag using UTC arithmetic, then convert back to the desired timezone for presentation. Example:
```sql
SELECT
    id,
    ts_utc,
    LAG(value) OVER (PARTITION BY id ORDER BY ts_utc
                     ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) AS lag_24h
FROM events;
```
If the source data are in local time, first cast to `TIMESTAMP WITH TIME ZONE` and normalise to UTC.  
**Follow-up:** What validation checks would you add to ensure no duplicate or missing hours around the DST shift?

### 10. Design a scalable feature pipeline that computes a weekly sum, a monthly max, and a cumulative count for each user, ready for model training on a distributed warehouse.
1. **Partitioning:** Store the raw events table partitioned by `user_id` and `event_date` (e.g., Hive/BigQuery partitioning).  
2. **CTE Layer:** Use three window expressions:
   ```sql
   SELECT
       user_id,
       event_date,
       SUM(amount) OVER (PARTITION BY user_id, DATE_TRUNC('week', event_date)
                         ORDER BY event_date
                         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS week_sum,
       MAX(amount) OVER (PARTITION BY user_id, DATE_TRUNC('month', event_date)) AS month_max,
       COUNT(*) OVER (PARTITION BY user_id ORDER BY event_date
                      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_count
   FROM events;
   ```
3. **Materialisation:** Write results to a feature table partitioned by `user_id` and `event_date`.  
4. **Incremental Updates:** Apply the pattern from [Using CTEs for Incremental Feature Updates](/library/concepts/sql-ctes-incremental-features/).  
5. **Performance:** Leverage clustering on `user_id` and `event_date` and enable parallel execution across shards as described in [SQL Partitioning and Sharding for Large‑Scale Training](/library/concepts/sql-partitioning-sharding/).  
**Follow-up:** How would you validate that the weekly and monthly windows are aligned correctly across month boundaries?

### 11. You notice that a rolling‑average query runs twice as long after a recent schema change that added a new column. What could be the cause and how would you investigate?
Adding a column can change the physical layout, causing the optimizer to choose a less efficient plan (e.g., disabling vectorised execution). It may also increase row size, leading to more I/O. I would:
- Examine the `EXPLAIN` plan before and after the change.
- Check if the new column is part of any index or if statistics need refreshing.
- Verify that the query still uses the intended partitioning key.
- Run a `ANALYZE` to update column statistics.
If the column is rarely used, consider storing it as a `VARCHAR` with compression or moving it to a separate table.  
**Follow-up:** What steps would you take to prevent regressions when future schema modifications are introduced?

### 12. Discuss how you would test the correctness of a lag‑based feature in a production data pipeline.
1. **Unit Test:** Create a small deterministic dataset and compare the query output against a hand‑calculated expected table.  
2. **Property Test:** Verify that `lag_1` of the first row per partition is `NULL` and that differences between consecutive rows equal the original delta.  
3. **Data Quality Checks:** Use assertions such as `COUNT(*) FILTER (WHERE lag IS NOT NULL AND original IS NULL) = 0`.  
4. **Back‑test:** Run the pipeline on a historical snapshot and compare the generated feature distribution to a baseline.  
5. **Monitoring:** Deploy a daily checksum or row‑count drift alert. See [Data Quality Checks in SQL for ML](/library/concepts/sql-data-quality-checks/).  
**Follow-up:** How would you automate regression detection for multiple lag windows (1‑day, 7‑day, 30‑day) in CI/CD?

### 13. Explain how window functions integrate with feature stores that serve online predictions.
Feature stores often materialise batch‑computed features in a key‑value store, but they may also expose real‑time windows via a SQL layer. A query like:
```sql
SELECT user_id,
       LAG(event_score) OVER (PARTITION BY user_id ORDER BY event_ts
                              ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) AS prev_score
FROM live_events
WHERE event_ts BETWEEN CURRENT_TIMESTAMP - INTERVAL '1 hour' AND CURRENT_TIMESTAMP;
```
provides the latest lagged value on demand. The store caches the partitioned ordering, enabling sub‑second latency. Integration points are described in [SQL window functions in machine‑learning pipelines](/library/glossary/sql-window-functions-ml-pipelines/).  
**Follow-up:** What consistency model would you choose for the lag feature when the underlying event stream is eventually consistent?

## Red flags in answers
- Claiming that `LAG` automatically fills missing dates without mentioning explicit date generation or interpolation.
- Ignoring the performance impact of `RANGE` frames on large tables and offering no indexing or partitioning strategy.
- Suggesting `GROUP BY` to compute a rolling metric and then claiming the original row granularity is preserved.
- Overlooking time‑zone handling when dealing with daily or weekly windows.
- Providing code that assumes a contiguous integer sequence for timestamps rather than handling irregular intervals.
- Failing to mention data‑quality checks or validation steps for lagged features.
- Proposing materialised views without discussing refresh strategies or incremental updates.
