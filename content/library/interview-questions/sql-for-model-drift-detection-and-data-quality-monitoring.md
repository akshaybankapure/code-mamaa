---
title: SQL for Model Drift Detection and Data Quality Monitoring
description: Learn interview‑ready SQL techniques for detecting model drift and monitoring data quality, with example queries, concepts and red‑flags.
track: sql-data
updated: 2026-12-30
review: flagged
---
Model drift and data‑quality monitoring are common topics for ML engineers, data scientists and senior data platform roles. Interviewers may probe basic SQL syntax, statistical drift metrics, and system‑design for large‑scale pipelines. Use this page to rehearse concise answers and to spot gaps in your preparation.  

## What interviewers are looking for  

- Ability to translate statistical drift concepts (e.g., population stability index, KL divergence) into pure‑SQL calculations.  
- Proficiency with window functions, CTEs and incremental aggregation for streaming or batch data.  
- Understanding of data‑quality patterns such as null‑rate spikes, out‑of‑range values, and schema drift.  
- Design sense for scalable monitoring: partitioning, materialised views, alert thresholds.  
- Debug‑first mindset: spotting why a drift query returns unexpected results.  

## Interview questions and answers  

### 1. What is model drift and which SQL‑friendly metric can you compute to detect it?  
**Answer:** Model drift is the change in the joint distribution of features and target between training and production data, causing degradation in predictive performance. A common SQL‑friendly metric is the Population Stability Index (PSI). PSI compares the binned distribution of a feature in a reference window versus a current window: `psi = sum_{b} (pct_ref_b - pct_cur_b) * log(pct_ref_b / pct_cur_b)`. The calculation can be expressed with `GROUP BY` on a discretised column and a `JOIN` of the two windows. A PSI above 0.2 typically signals meaningful drift.  
**Follow-up:** How would you choose the binning strategy for continuous features?  

### 2. Write a SQL query that computes PSI for a numeric feature `age` using weekly buckets.  
**Answer:**  
```sql
WITH ref AS (
    SELECT width_bucket(age, 0, 100, 10) AS bucket,
           COUNT(*)::float / (SELECT COUNT(*) FROM prod_data WHERE week = '2023-01-01') AS pct_ref
    FROM prod_data
    WHERE week = '2023-01-01'
    GROUP BY bucket
),
cur AS (
    SELECT width_bucket(age, 0, 100, 10) AS bucket,
           COUNT(*)::float / (SELECT COUNT(*) FROM prod_data WHERE week = '2023-02-01') AS pct_cur
    FROM prod_data
    WHERE week = '2023-02-01'
    GROUP BY bucket
)
SELECT SUM((ref.pct_ref - cur.pct_cur) * LN(ref.pct_ref / cur.pct_cur)) AS psi
FROM ref
JOIN cur USING (bucket);
```  
The query uses `width_bucket` for equal‑width bins and normalises counts to percentages.  
**Follow-up:** How would you handle buckets that appear in one window but not the other?  

### 3. Explain how you can use a window function to detect a sudden increase in missing values for a column `price`.  
**Answer:** A window function can compute the rolling null rate over a defined period. For example, `AVG(CASE WHEN price IS NULL THEN 1 ELSE 0 END) OVER (ORDER BY event_ts ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` yields the proportion of nulls in the last seven rows (or days if the data is daily). Comparing this rolling metric against a static threshold or its historic median highlights spikes. This approach avoids materialising an intermediate table and works on streaming inserts.  
**Follow-up:** Which window frame would you choose for a daily production feed and why?  

### 4. What SQL pattern would you use to maintain an up‑to‑date drift score for each feature without recomputing the whole history each day?  
**Answer:** Use an incremental CTE or materialised view that stores the previous period’s aggregated counts and merges the new batch with `INSERT … ON CONFLICT UPDATE`. The pattern resembles a running total: `WITH new AS (SELECT … FROM raw WHERE date = CURRENT_DATE) SELECT … FROM agg UNION ALL SELECT … FROM new GROUP BY …`. This is described in the “Using CTEs for Incremental Feature Updates” guide. It limits computation to the delta and keeps the drift scores current with O(1) per‑day work.  
**Follow-up:** How would you ensure the view stays consistent under concurrent writes?  

### 5. How can you detect schema drift (e.g., a new column appears) using pure SQL?  
**Answer:** Query the system catalog (`information_schema.columns`) for the target table and compare it to a stored baseline list. A simple anti‑join reveals new or missing columns: `SELECT c.column_name FROM information_schema.columns c WHERE c.table_name='features' EXCEPT SELECT column_name FROM baseline_schema;`. Scheduling this query daily and raising an alert when the result set is non‑empty flags schema drift.  
**Follow-up:** What steps would you take after detecting a new column?  

### 6. Describe how you would compute KL divergence between two categorical distributions stored in tables `ref_dist` and `cur_dist`.  
**Answer:** KL divergence is `sum p_ref * log(p_ref / p_cur)`. In SQL, join the two tables on the category key, compute the probability columns (`cnt / total_cnt`) and apply the formula:  

```sql
SELECT SUM(p_ref * LN(p_ref / p_cur)) AS kl_div
FROM (
    SELECT r.category,
           r.cnt::float / r.total AS p_ref,
           c.cnt::float / c.total AS p_cur
    FROM ref_dist r
    JOIN cur_dist c USING (category)
) sub;
```  

Both tables must contain a `total` row (sum of counts). This query works for any cardinality and can be wrapped in a stored procedure for periodic monitoring.  
**Follow-up:** How would you handle categories present in one distribution but not the other?  

### 7. A drift query you wrote returns `NULL` for the PSI value. What are the likely causes and how would you debug it?  
**Answer:** `NULL` can arise if any bucket has a zero proportion in the reference or current window, causing `log(0)` or division by zero. It can also result from missing rows in the join, leaving `pct_ref` or `pct_cur` null. To debug, first check bucket counts: `SELECT bucket, COUNT(*) FROM … GROUP BY bucket`. Then add `COALESCE(pct_ref, 0.0001)` and `COALESCE(pct_cur, 0.0001)` to avoid zeroes, or filter out empty buckets. Logging intermediate aggregates helps isolate the problematic bucket.  
**Follow-up:** What statistical justification exists for adding a small epsilon to probabilities?  

### 8. How would you design a SQL‑based alerting pipeline that flags any feature whose drift metric exceeds a configurable threshold?  
**Answer:** Create a table `feature_drift` with columns `feature_name`, `metric_value`, `recorded_at`. A scheduled job runs the drift calculations and inserts rows. Then a second job queries `SELECT * FROM feature_drift WHERE metric_value > threshold` and writes to an alerts table or pushes to a monitoring system via a webhook. Using partitioning on `recorded_at` (see “SQL Partitioning and Sharding for Large‑Scale Training”) keeps the table performant. Adding a `CHECK` constraint on `metric_value` prevents accidental negative values.  
**Follow-up:** How would you prevent duplicate alerts for the same drift event?  

### 9. Explain the trade‑offs between computing drift metrics in batch versus using a streaming window function.  
**Answer:** Batch computation (e.g., nightly) is simpler, leverages existing ETL schedules, and can process large historical windows, but introduces latency—drift is detected only after the batch finishes. Streaming window functions compute metrics in near real‑time as rows arrive, offering immediate detection, but they increase query complexity, require careful state management, and may strain the database if the window is large. Choosing between them depends on the SLA for drift detection and the volume of incoming data.  
**Follow-up:** Which database features (e.g., materialised views, incremental refresh) help bridge the gap?  

### 10. You need to monitor both feature drift and data‑quality issues (nulls, outliers) for 200 features. Sketch a scalable SQL architecture.  
**Answer:** Partition the raw feature table by ingestion date. Use a set of CTEs that compute per‑feature aggregates: null rate, min/max, PSI, and KL divergence. Store the results in a narrow `feature_metrics` table partitioned by `metric_date`. Schedule a nightly job that runs a single query using `UNION ALL` over the feature list, leveraging the `SQL Window Functions for Feature Engineering` cheat sheet for null‑rate windows and the `SQL Data Quality Checks in SQL for ML` guide for outlier detection (e.g., `CASE WHEN value < q1 - 1.5*iqr OR value > q3 + 1.5*iqr THEN 1 ELSE 0 END`). Index `feature_name` and `metric_date` for fast alert queries.  
**Follow-up:** How would you add a new feature to this pipeline without rewriting the whole query?  

### 11. How can you use a materialised view to accelerate PSI calculations for high‑cardinality categorical features?  
**Answer:** Pre‑aggregate counts per category and per time window into a materialised view:  

```sql
CREATE MATERIALISED VIEW cat_counts AS
SELECT category,
       DATE_TRUNC('week', event_ts) AS week,
       COUNT(*) AS cnt
FROM events
GROUP BY category, week;
```  

Then compute PSI by joining two weekly slices of the view, avoiding a full scan of the raw events table. Refresh the view incrementally (e.g., `REFRESH MATERIALIZED VIEW CONCURRENTLY`) after each ingestion batch. This reduces I/O and makes the drift query constant‑time relative to the number of categories.  
**Follow-up:** What are the consistency considerations when the view is refreshed concurrently?  

### 12. A production team asks you to explain why the model’s accuracy dropped last week. Which SQL‑based evidence would you provide?  
**Answer:** I would present three pieces of evidence: (1) a drift report showing PSI > 0.2 for the top three features, indicating distribution shift; (2) a null‑rate trend chart where `price` jumped from 0.1 % to 2 % using a rolling window query; (3) an outlier count where the 99th percentile of `duration` exceeded the historical max, suggesting data‑entry errors. Each metric is derived from simple SQL aggregations, and together they illustrate that both feature drift and data‑quality degradation contributed to the accuracy loss.  
**Follow-up:** How would you validate that the drift actually impacted model predictions?  

### 13. Design a SQL test suite that validates the correctness of your drift‑monitoring queries before deployment.  
**Answer:** Create a set of fixture tables with known distributions (e.g., `ref_fixture`, `cur_fixture`). Write assertions using `SELECT CASE WHEN <metric> = expected THEN 1 ELSE 0 END AS pass` and store results in a `test_results` table. Use a CI pipeline that runs `SELECT * FROM test_results WHERE pass = 0` and fails the build if any row appears. Include edge cases: zero counts, unseen categories, and extreme null rates. This mirrors unit testing for code and ensures regressions are caught early.  
**Follow-up:** How would you automate the generation of fixture data for continuous integration?  

### 14. What considerations are there when storing drift metrics in a highly‑available cloud data warehouse versus an on‑prem OLTP database?  
**Answer:** Cloud warehouses (e.g., Snowflake, BigQuery) excel at large‑scale scans and can store wide tables of historic metrics cheaply, but they have higher query latency for low‑latency alerts. OLTP systems provide sub‑second response for real‑time alerts but may struggle with full‑table scans needed for PSI on high‑cardinality features. Choose the warehouse for batch drift reports and the OLTP for alert thresholds, possibly replicating aggregated metrics via CDC. Also consider cost‑based optimisation: materialised views are cheaper in warehouses, while indexes are essential in OLTP.  
**Follow-up:** How would you keep the two stores synchronised?  

### 15. How would you extend your SQL drift monitoring to support multi‑model ensembles where each model consumes a different feature set?  
**Answer:** Store a mapping table `model_features(model_id, feature_name)`. Generate per‑model drift metrics by joining this mapping with the `feature_metrics` table and aggregating (e.g., average PSI) per model:  

```sql
SELECT mf.model_id,
       AVG(fm.psi) AS avg_psi,
       MAX(fm.null_rate) AS max_null
FROM model_features mf
JOIN feature_metrics fm USING (feature_name)
GROUP BY mf.model_id;
```  

This yields a concise health score for each ensemble component. Alerts can be raised at the model level, allowing targeted retraining. The approach scales because the heavy lifting remains in the feature‑level calculations, which are shared across models.  
**Follow-up:** How would you handle features that are shared across models but have different drift thresholds?
