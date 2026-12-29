---
title: SQL Joins and Data Normalisation for Model Training
description: Learn interview‑ready SQL join and normalization strategies to prevent data leakage, build consistent training sets, and optimise feature pipelines for ML...
track: sql-data
updated: 2026-12-29
review: flagged
---
Data‑science, ML‑engineer and senior data‑engineer roles frequently probe candidates on how they join tables and normalise data for model training. Junior interviews focus on correct join syntax and basic normal forms; senior interviews expect discussion of leakage, incremental pipelines and performance tuning. Use this page to rehearse concise answers, anticipate deeper follow‑ups, and spot common pitfalls.

## What interviewers are looking for
- Clear understanding of inner, left, right, full, and anti joins and when each is appropriate for feature construction.  
- Ability to map normalization forms to practical ML pipelines and explain trade‑offs between denormalisation for speed versus redundancy‑induced leakage.  
- Knowledge of how to structure joins to keep training, validation and test splits independent.  
- Experience with CTEs, window functions and incremental materialised views to update features without re‑joining the entire raw dataset.  
- Awareness of performance considerations (partitioning, sharding, indexing) for large‑scale training data.  

## Interview questions and answers

### 1. What is the difference between an inner join and a left outer join, and when would you prefer each for feature engineering?  
**Answer:** An inner join returns rows that have matching keys in both tables; a left outer join returns all rows from the left table and fills missing matches with NULL. For feature engineering, use an inner join when the feature must be present for every training example—e.g., joining user demographics to events where only users with known demographics are kept. Use a left join when missing features are acceptable and can be imputed later, such as attaching optional device attributes to click logs. Choosing the wrong join can either drop valuable examples (inner) or introduce systematic missingness that leads to leakage if imputed using future data.  
**Follow-up:** How would you handle the NULLs produced by the left join before feeding the data to a model?

### 2. Explain the concept of data leakage in the context of SQL joins and give a concrete example.  
**Answer:** Data leakage occurs when information that would not be available at inference time is inadvertently included in the training set. A classic join‑leakage example is joining a transactions table with a fraud‑label table on a transaction ID after the label is generated, then using aggregated statistics (e.g., total fraud count per user) as features. Because the label influences the aggregate, the model learns to predict the label directly, inflating performance. Prevent leakage by constructing features from data that predates the target event, typically by joining on timestamps and applying a “as‑of” condition or using a left join with a cutoff date.  
**Follow-up:** How would you enforce a temporal cutoff in SQL when building features for a time‑series model?

### 3. How do the first three normal forms (1NF, 2NF, 3NF) influence the design of a feature store?  
**Answer:** 1NF requires atomic columns, preventing multi‑valued fields that would complicate vectorisation. 2NF eliminates partial dependencies on a composite key, ensuring that each attribute depends on the whole key—useful when a fact table stores events keyed by (user_id, session_id) and attributes like device_type belong in a separate dimension table. 3NF removes transitive dependencies, so derived attributes (e.g., city → region) are stored once, avoiding redundancy that could cause inconsistent updates across joins. In a feature store, normalising to 3NF simplifies incremental updates and reduces the risk of stale or duplicated feature values, while selective denormalisation (e.g., pre‑joined tables for high‑throughput scoring) is performed deliberately with versioning to avoid leakage.  
**Follow-up:** When might you deliberately denormalise a table for model serving, and how would you mitigate the associated risks?

### 4. Describe how you would use a CTE to create an incremental feature that updates daily without recomputing the entire dataset.  
**Answer:** A common pattern is a “last‑processed” CTE that selects the maximum processing date from a materialised feature table, then unions new raw rows newer than that date, computes the feature, and inserts into the target table. Example:

```python
WITH latest AS (
    SELECT MAX(processed_date) AS max_date FROM user_daily_feat
),
new_events AS (
    SELECT *
    FROM events
    WHERE event_date > (SELECT max_date FROM latest)
)
INSERT INTO user_daily_feat
SELECT user_id,
       event_date,
       COUNT(*) AS daily_events
FROM new_events
GROUP BY user_id, event_date;
```

This approach limits work to the delta, keeps the feature table up‑to‑date, and avoids full recomputation. It also preserves reproducibility because the CTE explicitly records the cutoff.  
**Follow-up:** How would you ensure idempotency if the incremental job fails halfway through?

### 5. A model trained on a denormalised table shows a sudden drop in validation accuracy after a schema change. What debugging steps would you take in SQL?  
**Answer:** First, verify that the join logic still matches the original intent: compare row counts before and after the change using `EXCEPT` or `FULL OUTER JOIN` to spot missing or duplicated rows. Next, check for newly introduced NULLs or default values that may affect feature distributions (`SELECT COUNT(*) FROM table WHERE feature IS NULL`). Then, run descriptive statistics on key features (`AVG`, `STDDEV`) to detect shifts. Finally, confirm that temporal ordering is preserved—ensure that any new columns used in joins do not introduce future information. If the schema added a many‑to‑many relationship, consider aggregating with window functions to collapse duplicates before training.  
**Follow-up:** Which SQL window function would you use to compute a rolling mean for a newly added time‑based feature?

### 6. How can partitioning and sharding improve the performance of joins used in large‑scale training pipelines?  
**Answer:** Partitioning a table on the join key (e.g., `user_id`) colocates matching rows on the same physical storage segment, allowing the database to perform a *partition‑wise join* that avoids data movement. Sharding across multiple nodes distributes the workload, enabling parallel join execution. When training on billions of rows, this reduces I/O and network overhead dramatically. It also simplifies incremental feature updates because new partitions can be appended without rewriting existing data. However, the partitioning scheme must align with the most common join patterns; otherwise, the optimizer may fall back to costly hash joins.  
**Follow-up:** What metadata would you inspect to confirm that a partition‑wise join is being used?

### 7. Write a SQL query that creates a feature representing the count of distinct products purchased by each customer in the last 30 days, avoiding leakage into the label period.  
**Answer:** Assuming `purchases(purchase_id, customer_id, product_id, purchase_ts)` and a label table `fraud(label_id, purchase_id, label_ts)`, we can use a windowed sub‑query with a cutoff:

```python
WITH cutoff AS (
    SELECT MIN(label_ts) AS min_label_ts FROM fraud
)
SELECT p.customer_id,
       COUNT(DISTINCT p.product_id) AS prod_cnt_30d
FROM purchases p
JOIN cutoff c ON 1=1
WHERE p.purchase_ts BETWEEN c.min_label_ts - INTERVAL '30 days' AND c.min_label_ts
GROUP BY p.customer_id;
```

The `cutoff` CTE ensures we only look at purchases that occurred before the earliest label, preventing leakage.  
**Follow-up:** How would you adapt this query to generate a rolling feature for each day in a training window?

### 8. What are anti‑joins and how are they useful when preparing a clean training set?  
**Answer:** An anti‑join returns rows from the left table that have no matching key in the right table; in SQL it is expressed with `LEFT JOIN … WHERE right_key IS NULL` or `NOT EXISTS`. They are useful for excluding contaminated records, such as removing users who appear in a test set from the training data (`SELECT * FROM users u WHERE NOT EXISTS (SELECT 1 FROM test_users t WHERE t.user_id = u.user_id)`). This guarantees that the model never sees future test instances during training, preserving the integrity of evaluation.  
**Follow-up:** Can you write the anti‑join using the `EXCEPT` operator instead?

### 9. Discuss the trade‑offs between fully normalised schemas and denormalised “wide” tables for online inference latency.  
**Answer:** Normalised schemas minimise redundancy, simplify updates, and reduce storage, which is advantageous for batch feature engineering and data quality checks. However, at inference time each request may require multiple joins, increasing latency. Denormalised wide tables pre‑join the necessary dimensions, allowing a single row lookup, which is optimal for low‑latency serving. The trade‑off is that updates become more expensive and risk stale data; versioned snapshots or materialised views can mitigate this. A hybrid approach stores a denormalised serving table refreshed nightly while keeping the canonical normalised source for training and audit.  
**Follow-up:** How would you detect and resolve drift between the serving table and the source data?

### 10. A colleague suggests using `FULL OUTER JOIN` to combine training and validation data before splitting. Why is this a bad idea?  
**Answer:** A `FULL OUTER JOIN` merges rows from both sets, potentially creating duplicate rows where keys overlap. If the same entity appears in both training and validation, the join will produce a single combined row, effectively leaking validation information into the training set. Moreover, the resulting dataset may have NULLs for columns that exist only in one side, complicating feature handling. The correct approach is to keep the splits disjoint—use `UNION ALL` after ensuring non‑overlapping keys, or store them in separate tables and join only with auxiliary feature tables.  
**Follow-up:** What SQL clause would you use to guarantee that the splits are mutually exclusive?

### 11. How can you use window functions to create a lag feature without introducing future data? Provide a brief example.  
**Answer:** Window functions with `ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING` compute values from the previous row within a partition, respecting order. By ordering on a timestamp column, the lag feature only accesses past information. Example:

```python
SELECT user_id,
       event_ts,
       value,
       LAG(value, 1) OVER (PARTITION BY user_id ORDER BY event_ts) AS value_lag_1
FROM events;
```

Because the window is defined before the current row, the lag does not peek ahead, preserving causality. This technique is essential for time‑series models where future values must never be used as predictors.  
**Follow-up:** How would you handle the first row where the lag is NULL?

### 12. Design a data pipeline that materialises a feature table used by both batch training and real‑time scoring, ensuring no leakage and minimal recomputation.  
**Answer:** Start with a canonical, fully normalised source (events, users, products). Create a nightly batch job that:

1. Uses CTEs to compute aggregate features up to the previous day (e.g., total spend, distinct product count) and stores them in a materialised table `user_daily_feat`.
2. Publishes this table to a fast key‑value store for real‑time scoring, keyed by `user_id` and `date`.
3. For real‑time inference, a streaming job reads incoming events, joins with the latest snapshot via a left join on `user_id` and `date`, and computes incremental features (e.g., current session count) using window functions.  
The batch job ensures no future data is used (cutoff at midnight), while the streaming layer only adds features derived from events that have already occurred, preserving leakage safety. Incremental updates are limited to the day's delta, avoiding full recomputation.  
**Follow-up:** Which SQL construct would you use to guarantee exactly‑once semantics when the streaming job writes back updated aggregates?

## Red flags in answers
- Claiming that any join type automatically prevents leakage without mentioning temporal constraints.  
- Ignoring NULL handling after left or outer joins, suggesting they can be fed directly to models.  
- Recommending full denormalisation without discussing update complexity or version control.  
- Describing window functions without specifying the ordering clause, which can lead to nondeterministic results.  
- Suggesting `FULL OUTER JOIN` for combining train/validation sets, indicating misunderstanding of data split integrity.  
- Overlooking the need for idempotent incremental pipelines, which raises risk of duplicate feature rows.  
- Providing code that mixes SQL and Python syntax incorrectly, showing lack of practical execution knowledge.
