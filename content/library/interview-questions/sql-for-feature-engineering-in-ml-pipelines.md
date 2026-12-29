---
title: SQL for Feature Engineering in ML Pipelines
description: Master SQL‑based feature engineering for ML pipelines with interview‑ready questions, model answers, follow‑ups and red‑flag cues.
track: sql-data
updated: 2026-12-29
review: passed
---
Raw data preparation is a core skill for ML engineers, data scientists and senior data platform roles. Interviewers probe from basic aggregations to production‑grade feature pipelines; use this page to rehearse answers and spot gaps.  

## What interviewers are looking for  

- Clear mapping from business metric to SQL transformation.  
- Correct use of window functions, joins, CTEs and conditional logic for feature creation.  
- Awareness of data quality, leakage, and scalability concerns.  
- Ability to design incremental or online feature stores in pure SQL.  
- Communication of trade‑offs between simplicity, performance and maintainability.  

## Interview questions and answers  

### 1. What is a feature in the context of a machine‑learning pipeline, and how can you create a simple count‑based feature using SQL?  

A feature is a numeric or categorical attribute derived from raw data that the model consumes. For a count‑based feature, you aggregate rows per entity. Example:  

```sql
SELECT user_id, COUNT(*) AS purchase_cnt
FROM purchases
GROUP BY user_id;
```  

This yields one row per user with the total number of purchases, ready for join to the training table.  

**Follow‑up:** How would you handle users with zero purchases so they still appear in the feature table?  

### 2. Explain how a `LEFT JOIN` can be used to add a categorical feature from a lookup table without introducing data leakage.  

A `LEFT JOIN` merges the main fact table with a dimension table, preserving all rows from the fact side. By joining on a key that is static at prediction time (e.g., product category), you add the attribute without using future information. Example:  

```sql
SELECT f.*, d.category
FROM events f
LEFT JOIN product_dim d ON f.product_id = d.product_id;
```  

Since `d.category` is known at event time, it does not leak target information.  

**Follow‑up:** What would be the impact of using an `INNER JOIN` instead?  

### 3. How do you compute a rolling 7‑day average of a metric per user using window functions?  

```sql
-- Option 1: row‑based (works only if you have exactly one row per day)
AVG(metric) OVER (
    PARTITION BY user_id
    ORDER BY event_date
    ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
) AS avg_7d
```

If the data may have missing days, use a date‑based frame so the window always covers the last 7 calendar days:

```sql
AVG(metric) OVER (
    PARTITION BY user_id
    ORDER BY event_date
    RANGE BETWEEN INTERVAL '6' DAY PRECEDING AND CURRENT ROW
) AS avg_7d
```

The `PARTITION BY` isolates each user, `ORDER BY` defines the time axis, and the frame clause selects the appropriate 7‑day window. This pattern is covered in the [SQL Window Functions for Feature Engineering](/library/concepts/sql-window-functions-feature-engineering/).  

**Follow‑up:** Which resource explains window‑function patterns for feature engineering?  

### 4. Demonstrate how to create a lag feature (previous day’s sales) and handle missing values in the same query.  

```sql
SELECT
    store_id,
    sales_date,
    sales,
    LAG(sales) OVER (PARTITION BY store_id ORDER BY sales_date) AS sales_lag_1,
    COALESCE(
        LAG(sales) OVER (PARTITION BY store_id ORDER BY sales_date),
        0
    ) AS sales_lag_1_filled
FROM daily_sales;
```  

`LAG` returns the prior day's sales; `COALESCE` replaces `NULL` (first day) with a default, often zero or the mean. Choosing the imputation strategy should reflect business logic—zero may under‑state revenue for a newly opened store.  

**Follow‑up:** When might imputing zero be inappropriate?  

### 5. What is a CTE and how can it support incremental feature updates for a daily training pipeline?  

A Common Table Expression (CTE) is a temporary named result set defined with `WITH`. For incremental updates, you compute new rows in a CTE that selects only records newer than the last processed timestamp, then insert them:

```sql
WITH new_cte AS (
    SELECT *
    FROM raw_events
    WHERE event_timestamp > (SELECT MAX(event_timestamp) FROM feature_table)
)
INSERT INTO feature_table
SELECT *
FROM new_cte;
```

This avoids recomputing the entire feature set each run and keeps the SQL readable.  

**Follow‑up:** Where can you read more about using CTEs for incremental features?  

### 6. Describe a strategy to detect and flag out‑of‑range values for a numeric feature during preprocessing.  

Use conditional aggregation or `CASE` statements to create a flag column:  

```sql
CASE 
    WHEN value < lower_bound OR value > upper_bound THEN 1 
    ELSE 0 
END AS out_of_range_flag
```  

Bounds can be derived from domain knowledge or statistical percentiles (e.g., 1st and 99th). The flag can be used for downstream cleaning or as an additional binary feature.  

**Follow‑up:** How would you incorporate this check into a data‑quality monitoring query?  

### 7. How can you generate a one‑hot encoding for a low‑cardinality categorical column directly in SQL?  

Pivot the distinct categories using conditional aggregation:  

```sql
SELECT
    id,
    MAX(CASE WHEN category = 'A' THEN 1 ELSE 0 END) AS cat_A,
    MAX(CASE WHEN category = 'B' THEN 1 ELSE 0 END) AS cat_B,
    MAX(CASE WHEN category = 'C' THEN 1 ELSE 0 END) AS cat_C
FROM source
GROUP BY id;
```  

Each `MAX(CASE…)` creates a binary column. This works when the cardinality is small; otherwise it becomes unwieldy and may hurt query performance.  

**Follow‑up:** What are the scalability concerns of this approach?  

### 8. Explain how you would compute a user‑level propensity score using aggregated historical clicks and conversions.  

```sql
SELECT
    user_id,
    SUM(click) AS total_clicks,
    SUM(conversion) AS total_conversions,
    CASE 
        WHEN SUM(click) = 0 THEN 0
        ELSE CAST(SUM(conversion) AS FLOAT) / CAST(SUM(click) AS FLOAT)
    END AS propensity
FROM interaction_log
GROUP BY user_id;
```  

`propensity` is the empirical conversion rate, a useful feature for downstream ranking models.  

**Follow‑up:** How could you smooth extreme ratios for users with few clicks?  

### 9. A production model receives a new batch of data each hour. Outline a SQL‑based pipeline that updates rolling aggregates without full recomputation.  

1. Store raw events in a partitioned table by hour.  
2. Use an incremental CTE that selects only the new hour’s rows.  
3. Upsert the aggregates with a standard `MERGE` (or the vendor‑specific upsert) so that sums and counts are adjusted:

```sql
MERGE INTO agg_table AS tgt
USING (
    SELECT
        entity_id,
        SUM(metric) AS metric_sum,
        COUNT(*)    AS metric_cnt,
        hour
    FROM new_events
    GROUP BY entity_id, hour
) AS src
ON tgt.entity_id = src.entity_id AND tgt.hour = src.hour
WHEN MATCHED THEN
    UPDATE SET
        metric_sum = tgt.metric_sum + src.metric_sum,
        metric_cnt = tgt.metric_cnt + src.metric_cnt
WHEN NOT MATCHED THEN
    INSERT (entity_id, hour, metric_sum, metric_cnt)
    VALUES (src.entity_id, src.hour, src.metric_sum, src.metric_cnt);
```

4. Re‑calculate derived features (e.g., averages) on the much smaller aggregate table.  

Partitioning keeps scans fast, and the incremental step avoids full table scans.  

**Follow‑up:** Which internal page discusses SQL partitioning for large‑scale training?  

### 10. How would you prevent target leakage when engineering a feature that depends on future events?  

Only use information available at prediction time. Implement a cut‑off timestamp in the query, e.g., `WHERE event_timestamp <= prediction_timestamp`. For time‑window features, join on a range that ends at the prediction moment, never beyond. Additionally, validate the feature set by training on a hold‑out period and confirming that performance does not drop when future data is excluded.  

**Follow‑up:** Give an example of a common leakage pitfall in click‑through‑rate features.  

### 11. Design a SQL query that creates a time‑series lag‑difference feature (Δsales = sales_today – sales_7days_ago) for each store.  

```sql
WITH sales_ranked AS (
    SELECT
        store_id,
        sales_date,
        sales,
        LAG(sales, 7) OVER (PARTITION BY store_id ORDER BY sales_date) AS sales_7d_ago
    FROM daily_sales
)
SELECT
    store_id,
    sales_date,
    sales,
    sales - sales_7d_ago AS delta_7d
FROM sales_ranked;
```  

`LAG(sales, 7)` fetches the value 7 rows earlier, which corresponds to “7 days ago” only when the table has a dense daily record per store. If dates are missing, you need a date‑based join (e.g., self‑join on `sales_date = DATE_SUB(current_date, INTERVAL 7 DAY)`).  

**Follow‑up:** How would you handle missing `sales_7d_ago` for the first seven days?  

### 12. In an imbalanced classification problem, what SQL technique can you use to create a balanced training set?  

Perform stratified sampling using `ROW_NUMBER()` per class. Example:  

```sql
WITH labelled AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY label ORDER BY RANDOM()) AS rn
    FROM events
)
SELECT *
FROM labelled
WHERE (label = 1 AND rn <= 5000)          -- minority class
   OR (label = 0 AND rn <= 50000);        -- majority class down‑sampled
```  

This creates a controlled ratio of positive to negative examples while keeping the query pure SQL.  

**Follow‑up:** What are the drawbacks of down‑sampling versus up‑sampling in SQL?  

### 13. Senior design: Sketch a SQL‑based feature store architecture that supports both batch training and real‑time inference, and explain how you would monitor feature drift.  

A typical architecture stores raw events in a partitioned, append‑only table. Batch pipelines materialise stable features nightly into a `features_batch` table using CTEs and window aggregates. Real‑time inference reads from a `features_live` view that joins the latest raw rows (e.g., last 5 minutes) with the batch table, applying the same window definitions but limited to the current window. Both tables are indexed on the primary entity key and timestamp.  

For drift monitoring, schedule a daily query that compares the distribution of a key feature between the batch snapshot and the live view, using `APPROX_PERCENTILE` or `STDDEV`. Store the statistics in a `feature_monitor` table; alerts trigger when the KL‑divergence or a simple z‑score exceeds a threshold. This approach keeps all logic in SQL and leverages the database’s partition pruning for scalability.  

**Follow‑up:** Which page covers SQL aggregation pipelines for online learning that could inspire the live view implementation?  

## Red flags in answers  

- Claiming that `GROUP BY` alone can produce lag features without window functions.  
- Ignoring data leakage and suggesting joins on future target columns.  
- Proposing one‑hot encoding for high‑cardinality fields without discussing dimensionality explosion.  
- Suggesting full table recomputation for hourly updates, indicating lack of incremental thinking.  
- Using vague terms like “good performance” without mentioning indexes, partitioning, or query plans.  
- Overlooking handling of NULLs or edge cases (first rows in lag, users with no history).  
- Stating that SQL can replace all feature‑engineering steps, ignoring the need for external libraries for complex transforms.
