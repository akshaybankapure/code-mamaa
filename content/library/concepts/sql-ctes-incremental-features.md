---
title: Using CTEs for Incremental Feature Updates
description: Learn how Common Table Expressions (CTEs) simplify incremental feature updates for model retraining, with intuition, mechanics, code, trade‑offs and...
track: sql-data
updated: 2026-12-22
review: flagged
---
Incremental feature updates use a Common Table Expression (CTE) to compute only the rows that have changed since the last training run, avoiding a full recompute of the feature store. This matters because it reduces ETL latency, cuts compute cost, and keeps models refreshed with fresh data while preserving reproducibility.

## Intuition  

When a model is retrained nightly, most of the underlying raw tables stay the same; only a fraction of rows are new or have been corrected. A naïve pipeline would re‑run every aggregation, join, and window function over the entire dataset, which is wasteful and can introduce timing jitter. A CTE lets you define a temporary result set that isolates the delta (new or updated rows), then join that delta back to the existing feature table. The database engine materialises the CTE once, so the same logic can be reused in multiple downstream SELECTs without repeating expensive sub‑queries. Think of a CTE as a “named sub‑query” that lives for the duration of a single statement, enabling a clean, readable incremental pipeline.

## How it works  

1. **Identify the delta** – Use a watermark column (e.g., `updated_at` or an incrementing `event_id`) to select rows that arrived after the last successful run.  
   ```sql
   WITH delta AS (
       SELECT *
       FROM raw_events
       WHERE updated_at > (SELECT last_run FROM control_table)
   )
   ```

2. **Compute new feature values** – Apply the same feature logic that you would on the full table, but only on `delta`. This may involve window functions, aggregations, or joins.  
   ```sql
   , delta_features AS (
       SELECT
           user_id,
           COUNT(*)               AS event_cnt_7d,
           AVG(amount)            AS avg_amount_7d,
           ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_ts DESC) AS rn
       FROM delta
       WHERE event_ts >= CURRENT_DATE - INTERVAL '7 days'
       GROUP BY user_id
   )
   ```

3. **Merge with the persisted feature store** – Use a `MERGE` (or `INSERT … ON CONFLICT`) to upsert the new rows and replace stale rows for users that appear in the delta.  
   ```sql
   MERGE INTO user_features AS tgt
   USING delta_features AS src
   ON tgt.user_id = src.user_id
   WHEN MATCHED THEN
       UPDATE SET
           event_cnt_7d = src.event_cnt_7d,
           avg_amount_7d = src.avg_amount_7d,
           last_updated = CURRENT_TIMESTAMP
   WHEN NOT MATCHED THEN
       INSERT (user_id, event_cnt_7d, avg_amount_7d, last_updated)
       VALUES (src.user_id, src.event_cnt_7d, src.avg_amount_7d, CURRENT_TIMESTAMP);
   ```

4. **Update the watermark** – Record the high‑water mark for the next run.  
   ```sql
   UPDATE control_table
   SET last_run = (SELECT MAX(updated_at) FROM raw_events);
   ```

**Key formulas** (expressed in plain text):  

- `delta = SELECT * FROM source WHERE watermark_column > last_watermark`  
- `feature_i = aggregation_i(delta)`, where `aggregation_i` may be `COUNT`, `AVG`, `SUM`, or a window function such as `ROW_NUMBER`.  
- `MERGE` logic: if a key exists, replace; otherwise insert.  

The CTE chain (`delta` → `delta_features` → `MERGE`) isolates each step, making the statement easy to read and debug. Because the CTE is evaluated once, the same filtered rows are reused for every feature column, avoiding duplicate scans.

## Worked example  

Suppose we have a table `transactions` with columns `user_id`, `amount`, `event_ts`, and `updated_at`. We want a 30‑day rolling sum of `amount` for each user, updated nightly.

```python
import pandas as pd
import sqlite3

# Mock data
conn = sqlite3.connect(":memory:")
conn.executescript("""
CREATE TABLE transactions (
    user_id INTEGER,
    amount REAL,
    event_ts DATE,
    updated_at TIMESTAMP
);
INSERT INTO transactions VALUES
(1, 10, '2024-11-01', '2024-11-20 08:00'),
(1, 20, '2024-11-15', '2024-11-20 08:00'),
(2, 5,  '2024-11-10', '2024-11-20 08:00');
CREATE TABLE control (last_run TIMESTAMP);
INSERT INTO control VALUES ('2024-11-19 00:00');
CREATE TABLE user_features (
    user_id INTEGER PRIMARY KEY,
    amount_30d REAL,
    last_updated TIMESTAMP
);
""")

sql = """
WITH delta AS (
    SELECT *
    FROM transactions
    WHERE updated_at > (SELECT last_run FROM control)
),
delta_features AS (
    SELECT
        user_id,
        SUM(amount) AS amount_30d
    FROM delta
    WHERE event_ts >= DATE('now', '-30 days')
    GROUP BY user_id
)
MERGE INTO user_features AS tgt
USING delta_features AS src
ON tgt.user_id = src.user_id
WHEN MATCHED THEN
    UPDATE SET amount_30d = src.amount_30d,
               last_updated = CURRENT_TIMESTAMP
WHEN NOT MATCHED THEN
    INSERT (user_id, amount_30d, last_updated)
    VALUES (src.user_id, src.amount_30d, CURRENT_TIMESTAMP);
"""

# SQLite does not support MERGE; emulate with INSERT OR REPLACE for demo
sql_emulated = """
WITH delta AS (
    SELECT *
    FROM transactions
    WHERE updated_at > (SELECT last_run FROM control)
),
delta_features AS (
    SELECT
        user_id,
        SUM(amount) AS amount_30d
    FROM delta
    WHERE event_ts >= DATE('now', '-30 days')
    GROUP BY user_id
)
INSERT OR REPLACE INTO user_features (user_id, amount_30d, last_updated)
SELECT user_id, amount_30d, CURRENT_TIMESTAMP FROM delta_features;
"""

conn.executescript(sql_emulated)
# Update watermark
conn.execute("UPDATE control SET last_run = (SELECT MAX(updated_at) FROM transactions)")
print(pd.read_sql("SELECT * FROM user_features", conn))
```

The script selects only rows with `updated_at` later than the stored watermark, aggregates them, and upserts the result. Running it again without new rows does nothing, proving the incremental nature.

## When to use it and trade‑offs  

| Situation | Benefits of CTE‑based incremental update | Drawbacks |
|-----------|------------------------------------------|-----------|
| Nightly batch retraining on moderate‑size tables (≤ hundreds of millions rows) | Scans only the delta, reduces I/O by 70‑90 % in typical churn scenarios | Requires a reliable watermark; missing or out‑of‑order data can cause gaps |
| Real‑time feature serving (sub‑second latency) | CTEs keep the SQL statement atomic; easier to embed in streaming SQL engines | Not a substitute for true streaming pipelines; still batch‑oriented |
| Highly volatile source tables (many updates per minute) | Incremental logic still works if watermark is fine‑grained (e.g., microseconds) | Frequent small merges may cause contention and lock overhead |
| Multi‑step feature pipelines with many joins | CTEs avoid re‑joining the raw table for each step, improving planner optimisation | Complex CTE chains can hit recursion limits or exceed memory if the delta is large |

In practice, combine CTEs with partitioning ([SQL Partitioning and Sharding for Large‑Scale Training](/library/concepts/sql-partitioning-sharding/)) to keep each merge confined to a single partition, further reducing lock contention.

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using `SELECT *` in the delta CTE | Pulls unnecessary columns, inflates I/O and memory | Explicitly list only columns needed for feature calculations |
| Forgetting to advance the watermark after a failed run | Subsequent runs reprocess the same rows, leading to duplicate updates | Wrap the whole statement in a transaction; only commit the watermark if the merge succeeds |
| Mixing old and new rows in the same aggregation | Double‑counts historic data because the delta is not isolated | Ensure every aggregation references only the `delta` CTE or joins back to the persisted feature table with a `LEFT JOIN` that filters out existing rows |
| Assuming CTE materialisation is free | Some engines (e.g., PostgreSQL) may inline the CTE, causing repeated scans | Use `MATERIALIZED` hint where supported, or test the query plan with `EXPLAIN` |
| Ignoring null handling in window functions | `COUNT(*)` vs `COUNT(col)` can change feature values when new rows contain nulls | Apply `COALESCE` or filter nulls explicitly in the CTE |

## How interviewers test this  

*Typical question*: “Explain how you would update a user‑level feature store nightly without recomputing the whole table.”  

A strong answer mentions:  

1. Identify a high‑water mark (e.g., `max(updated_at)`).  
2. Use a CTE to select only rows newer than the watermark.  
3. Compute the same feature logic on that delta.  
4. Upsert the results into the feature table with `MERGE` or `INSERT … ON CONFLICT`.  
5. Update the watermark atomically.  

*Follow‑up probes*:  

- “What if the source table can receive out‑of‑order events?” – discuss idempotent merges, late‑arrival handling, and possible use of a buffering window.  
- “How would you guarantee that the incremental pipeline scales to billions of rows?” – bring up partitioning, clustering keys, and materialised CTE hints.  
- “Show a minimal SQL snippet that demonstrates the pattern.” – write a concise CTE‑MERGE example.  

Interviewers also like to ask about trade‑offs: “When would you prefer a full recompute over an incremental CTE?” – answer should reference data quality, schema changes, and high churn rates.

## Frequently asked questions  

### How does a CTE differ from a temporary table?  
A CTE is scoped to a single statement and is not persisted on disk, whereas a temporary table lives for the session and can be indexed. CTEs are lighter weight for short‑lived, read‑only pipelines, but temporary tables may be faster if the delta must be reused across multiple statements.

### Can I chain multiple deltas in one query?  
Yes. You can define several CTEs (`delta_events`, `delta_profiles`) and join them together before the final `MERGE`. Each CTE is evaluated once, so the total scan cost is the sum of the individual deltas.

### What if my database does not support `MERGE`?  
Use `INSERT … ON CONFLICT` (PostgreSQL), `INSERT OR REPLACE` (SQLite), or a two‑step `UPDATE` followed by `INSERT` wrapped in a transaction. The logic remains the same: upsert based on the primary key.

### How do I handle deletions in the source data?  
Include a flag column (e.g., `is_deleted`) in the delta CTE and add a `WHEN MATCHED AND src.is_deleted = true THEN DELETE` clause in the `MERGE`. This keeps the feature store consistent with soft‑deletes.

### Is it safe to rely on `updated_at` as a watermark?  
Only if the source system guarantees monotonic timestamps and no clock skew. If not, use a strictly increasing surrogate key (e.g., `event_id`) or a combination of both to avoid missing rows.  

---  

By structuring incremental feature updates with CTEs, you obtain a clear, maintainable SQL statement that processes only what has changed, reduces compute waste, and fits naturally into automated ML retraining pipelines.
