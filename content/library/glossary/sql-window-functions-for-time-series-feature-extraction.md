---
title: SQL window functions for time‑series feature extraction
description: Learn how to use SQL window functions to compute rolling statistics and lag features for time‑series data, a key skill for MLOps interviews
track: mlops
updated: 2026-12-16
review: passed
---
SQL window functions allow aggregation and transformation over a defined partition of rows without collapsing them into a single result. They are ideal for extracting time‑series features such as moving averages, differences, or lagged values directly in the database, reducing data movement and enabling efficient feature pipelines.  

## Explanation  
Window functions operate on a *window* of rows defined by `OVER (PARTITION BY … ORDER BY … ROWS BETWEEN …)`. The window can be a fixed number of preceding rows, a range of timestamps, or a dynamic offset. For a moving average over the last k rows, the formula is  

`avg_col = SUM(col) OVER (PARTITION BY id ORDER BY ts ROWS BETWEEN k-1 PRECEDING AND CURRENT ROW) / k`  

A lag feature simply shifts a column by n rows:  

`lag_col = LAG(col, n) OVER (PARTITION BY id ORDER BY ts)`  

These expressions are evaluated per row, preserving the original row count while adding new columns.  

## Example  
```sql
SELECT
  id,
  ts,
  value,
  AVG(value) OVER (PARTITION BY id ORDER BY ts ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS mov_avg_3,
  LAG(value, 1) OVER (PARTITION BY id ORDER BY ts) AS prev_value
FROM sensor_readings
ORDER BY id, ts;
```  
For a device with readings at 10 s, 20 s, 30 s, the `mov_avg_3` at 30 s uses values at 10, 20, 30; `prev_value` at 30 s is the value at 20 s.  

## Why it matters in interviews  
Candidates must demonstrate the ability to engineer features in production‑grade data stores. SQL window functions show knowledge of efficient, scalable feature extraction and reduce the need for external ETL jobs. Interviewers often ask for examples of rolling statistics or lag features; knowing the exact syntax and performance implications is a strong differentiator.  

## Related terms  
- **Partitioning** – grouping rows for independent window calculations.  
- **Row‑level security** – restricting window results to a user’s data.  
- **CTE (Common Table Expression)** – often used to stage window results before further joins.  
- **Materialized view** – precomputing windowed aggregates for high‑frequency queries.  
- **Feature Store** – storing window‑derived features for reuse across models.  

## Frequently asked questions  
### What is the difference between `ROWS` and `RANGE` in a window frame?  
`ROWS` counts physical rows, while `RANGE` counts values relative to the current row’s ordering column (e.g., timestamps). Use `ROWS` for fixed‑size windows, `RANGE` for time‑based windows.  

### How do I handle NULLs in window aggregates?  
Aggregates like `SUM` and `AVG` ignore NULLs by default. If you need to treat NULLs as zeros, wrap the column with `COALESCE(col, 0)` before the aggregate.  

### Can I use window functions in a `WHERE` clause?  
No. Window functions must appear in the `SELECT`, `ORDER BY`, or `QUALIFY` (BigQuery) clauses. To filter based on a window result, wrap the query in a CTE or subquery and apply the filter in an outer query.
