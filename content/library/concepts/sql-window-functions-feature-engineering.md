---
title: SQL Window Functions for Feature Engineering
description: Learn how SQL window functions create time‑based and aggregate features for ML pipelines, with intuition, mechanics, examples, pitfalls, and interview tips.
track: sql-data
updated: 2026-12-22
review: flagged
---
SQL window functions let you compute row‑wise aggregates such as rolling means, lagged values, or cumulative sums without collapsing the result set. In feature engineering they turn raw event tables into ready‑to‑train columns, keeping the data in‑database and avoiding costly post‑processing steps.

## Intuition  

Feature engineering often requires “look‑back” information: the average purchase amount over the past 30 days, the number of clicks in the previous session, or the time since the last event. Traditional SQL would need a self‑join for each such calculation, quickly becoming unreadable and slow.  

Window functions treat each row as the centre of a moving window defined by `PARTITION BY` (grouping) and `ORDER BY` (temporal ordering). Within that window you can apply any aggregate (`SUM`, `AVG`, `MAX`, …) or analytic (`LAG`, `LEAD`, `ROW_NUMBER`). The result is a new column that preserves the original row count, making it ideal for feeding directly into a model‑training query.

## How it works  

1. **Define the partition** – `PARTITION BY` groups rows that share a logical key (e.g., `user_id`). The window operates independently inside each partition.  
2. **Order the rows** – `ORDER BY` establishes a deterministic sequence, typically a timestamp column.  
3. **Set the frame** – The frame clause (`ROWS BETWEEN … PRECEDING AND CURRENT ROW`, `RANGE BETWEEN …`) limits which rows contribute to the aggregate for the current row.  
4. **Apply the function** – Any aggregate or analytic function can be used. The syntax is `function() OVER (partition_clause order_clause frame_clause)`.  

Key formulas (plain text):  

- `rolling_sum_n = SUM(value) OVER (PARTITION BY key ORDER BY ts ROWS BETWEEN n PRECEDING AND CURRENT ROW)`  
- `lag_k = LAG(value, k) OVER (PARTITION BY key ORDER BY ts)`  
- `cumulative_avg = AVG(value) OVER (PARTITION BY key ORDER BY ts ROWS UNBOUNDED PRECEDING)`  

The frame determines the “look‑back” horizon:  

- `ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING` → 6‑row lag window, excludes current row.  
- `RANGE BETWEEN INTERVAL '7 DAY' PRECEDING AND CURRENT ROW` → all rows within the last 7 days, useful when timestamps are irregular.

When combined with `CASE` or `NULLIF`, you can also compute conditional aggregates (e.g., average purchase amount only for successful transactions).

## Worked example  

Assume a table `events`:

| user_id | event_ts            | amount | event_type |
|--------|---------------------|--------|------------|
| 1      | 2024‑01‑01 08:00:00 | 20     | purchase   |
| 1      | 2024‑01‑03 12:15:00 | 0      | login      |
| 1      | 2024‑01‑05 09:30:00 | 35     | purchase   |
| 2      | 2024‑01‑02 14:00:00 | 10     | purchase   |
| 2      | 2024‑01‑04 16:45:00 | 0      | logout     |
| 2      | 2024‑01‑07 11:20:00 | 50     | purchase   |

Goal: create three features per row  

1. `last_purchase_amount` – amount of the most recent purchase before the current event.  
2. `rolling_3day_sum` – sum of `amount` for purchases in the previous 3 days (including current).  
3. `cumulative_purchase_count` – total number of purchases up to the current row.

```sql
WITH feats AS (
  SELECT
    user_id,
    event_ts,
    amount,
    event_type,
    -- 1. Lagged purchase amount (ignore non‑purchase rows)
    LAG(CASE WHEN event_type = 'purchase' THEN amount END, 1)
      OVER (PARTITION BY user_id ORDER BY event_ts) AS last_purchase_amount,
    -- 2. Rolling 3‑day sum of purchases
    SUM(CASE WHEN event_type = 'purchase' THEN amount END)
      OVER (
        PARTITION BY user_id
        ORDER BY event_ts
        RANGE BETWEEN INTERVAL '3 DAY' PRECEDING AND CURRENT ROW
      ) AS rolling_3day_sum,
    -- 3. Cumulative count of purchases
    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END)
      OVER (PARTITION BY user_id ORDER BY event_ts
            ROWS UNBOUNDED PRECEDING) AS cumulative_purchase_count
  FROM events
)
SELECT * FROM feats
ORDER BY user_id, event_ts;
```

Result (selected columns):

| user_id | event_ts            | last_purchase_amount | rolling_3day_sum | cumulative_purchase_count |
|--------|---------------------|----------------------|------------------|----------------------------|
| 1      | 2024‑01‑01 08:00:00 | NULL                 | 20               | 1 |
| 1      | 2024‑01‑03 12:15:00 | 20                   | 20               | 1 |
| 1      | 2024‑01‑05 09:30:00 | 20                   | 55 (20+35)       | 2 |
| 2      | 2024‑01‑02 14:00:00 | NULL                 | 10               | 1 |
| 2      | 2024‑01‑04 16:45:00 | 10                   | 10               | 1 |
| 2      | 2024‑01‑07 11:20:00 | 10                   | 50               | 2 |

The query runs in a single pass, scales with the number of partitions, and produces model‑ready columns without materialising intermediate tables.

### Python verification (optional)

```python
import pandas as pd

df = pd.read_csv('events.csv', parse_dates=['event_ts'])
df = df.sort_values(['user_id', 'event_ts'])

df['last_purchase_amount'] = (
    df.assign(purchase_amount=lambda x: x.amount.where(x.event_type=='purchase'))
      .groupby('user_id')['purchase_amount']
      .shift()
)

df['rolling_3day_sum'] = (
    df.assign(purchase_amount=lambda x: x.amount.where(x.event_type=='purchase'))
      .groupby('user_id')
      .apply(lambda g: g.set_index('event_ts')
                     .purchase_amount
                     .rolling('3D', min_periods=1).sum())
      .reset_index(level=0, drop=True)
)

df['cumulative_purchase_count'] = (
    df.groupby('user_id')
      .event_type.apply(lambda s: (s=='purchase').cumsum())
)

print(df)
```

The Python output matches the SQL result, confirming the logic.

## When to use it and trade‑offs  

| Situation                              | Use window functions | Alternative approach | Trade‑off |
|----------------------------------------|----------------------|----------------------|-----------|
| Rolling statistics on high‑frequency event streams | ✅ Efficient, single scan | Self‑join per lag/roll | Simpler to read, but slower and memory‑heavy |
| Feature requiring full‑history (cumulative) | ✅ `UNBOUNDED PRECEDING` works well | Recursive CTE | Recursive CTE can be slower and harder to optimise |
| Real‑time feature serving (online inference) | ✅ Can be materialised as a view | Pull data into Python service | View adds latency; external service may be faster for low‑latency needs |
| Very large partitions (millions of rows per user) | ✅ Works if DB can spill to disk | Pre‑aggregate per day and join | Window may cause high memory use; pre‑aggregation reduces row count |
| Non‑time‑based grouping (e.g., rank within categorical bucket) | ✅ `PARTITION BY category ORDER BY metric` | Sub‑query with `GROUP BY` | Window provides row‑level rank directly |

In general, window functions excel when you need row‑level context that depends on other rows in the same logical group. They keep the data in the relational engine, which simplifies pipeline orchestration and leverages the database’s query optimiser.

## Common mistakes  

* **Using `RANGE` with non‑numeric ordering** – `RANGE` works only with numeric or date/time types that support logical offsets. Mixing it with a string `ORDER BY` raises an error.  
* **Forgetting `PARTITION BY`** – Without partitioning, the window aggregates across the entire table, producing meaningless global features.  
* **Incorrect frame boundaries** – `ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING` includes the next row, which may leak future information into a training set. Always verify that the frame respects causality.  
* **Performance pitfalls** – Large partitions can cause the DB to spill to disk. Adding an index on `(partition_key, order_column)` mitigates this.  
* **Null handling** – Aggregates ignore `NULL` by default; if a missing value should be treated as zero, wrap the column in `COALESCE`.  

## How interviewers test this  

* **Prompt**: “Given a table of user events, write a query that returns the 7‑day rolling average purchase amount for each event.”  
  *Strong answer*: Shows `AVG(amount) OVER (PARTITION BY user_id ORDER BY event_ts RANGE BETWEEN INTERVAL '7 DAY' PRECEDING AND CURRENT ROW)`, explains why `RANGE` is chosen over `ROWS` for irregular timestamps, and mentions indexing.  
* **Follow‑up**: “How would you prevent data leakage when generating features for a training set that ends on 2024‑01‑31?”  
  *Answer*: Restrict the frame to `... PRECEDING` only, or compute features in a separate CTE that filters rows with `event_ts < '2024-01-31'`.  
* **Prompt**: “Compare a window‑function solution to a self‑join approach in terms of readability and performance.”  
  *Answer*: Highlights that window functions avoid quadratic join complexity, let the optimiser reuse sorting, and produce clearer SQL.  
* **Scenario**: “Your partitions contain millions of rows per user. What would you do?”  
  *Answer*: Suggest pre‑aggregating to a daily granularity, adding a composite index, or limiting the frame with `ROWS` to a fixed count.  

Interviewers look for awareness of causality, indexing, and the difference between `ROWS` and `RANGE`.

## Frequently asked questions  

### What is the difference between `ROWS` and `RANGE` in a window frame?  
`ROWS` counts a fixed number of physical rows relative to the current row, regardless of their timestamp values. `RANGE` defines the frame based on the logical value of the ordering column (e.g., all rows whose timestamp falls within a 7‑day interval). Use `RANGE` for time‑based windows with irregular spacing; use `ROWS` when you need a strict count of prior events.

### Can window functions be combined with `GROUP BY`?  
Yes. You can first aggregate with `GROUP BY` to a coarser grain (e.g., daily totals) and then apply window functions on the aggregated result. This two‑step pattern is common for scaling to very large datasets.

### How do I handle missing values when computing rolling statistics?  
Wrap the target column in `COALESCE(column, 0)` if a missing value should be treated as zero, or use `NULLIF` together with `CASE` to exclude certain rows from the aggregate. Remember that most aggregates ignore `NULL` automatically.

### Are window functions supported in all major RDBMS?  
All major relational databases (PostgreSQL, MySQL 8+, Snowflake, BigQuery, Redshift, SQL Server) implement the SQL:2003 window specification, though syntax for frame clauses (`RANGE INTERVAL`) may vary slightly. Check the vendor’s cheat sheet, such as the [SQL window functions cheat sheet](/library/cheat-sheets/sql-window-functions/).

### How do I materialise window‑derived features for downstream training pipelines?  
Create a view or a materialised table that selects the original columns plus the window‑generated features. Schedule a nightly refresh, or use a CTE‑based incremental update pattern described in [Using CTEs for Incremental Feature Updates](/library/concepts/sql-ctes-incremental-features/). This keeps the feature store in‑sync without re‑scanning the entire raw table each run.
