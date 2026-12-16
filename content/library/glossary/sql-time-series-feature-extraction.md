---
title: SQL for time‑series feature extraction
description: Learn how to use SQL lag, lead, rolling windows, and trend calculations to engineer time‑series features for ML models, with code, examples, and interview tips
track: sql-data
updated: 2026-12-15
review: passed
---
Time‑series feature extraction in SQL refers to computing lagged, lead, moving‑average, and trend metrics directly in the database, enabling downstream ML models to ingest engineered features without additional ETL steps.  

## Explanation  
Lag and lead functions shift a column by a specified offset within a window. For example, `lag(price, 1) over (partition by id order by ts)` returns the previous price for each row.  
Rolling statistics aggregate over a window frame, e.g. `avg(price) over (partition by id order by ts rows between 4 preceding and current row)` gives a 5‑day moving average. Trend calculations often use linear regression over a window: `slope = cov(ts, price) / var(ts)` where `cov` and `var` are window aggregates.  

## Example  
```python
-- Compute 3‑period lag and 3‑period moving average for each customer
SELECT
  id,
  ts,
  price,
  lag(price, 3) OVER (PARTITION BY id ORDER BY ts) AS price_lag3,
  avg(price) OVER (PARTITION BY id ORDER BY ts
                   ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS ma3
FROM sales
ORDER BY id, ts;
```  

## Why it matters in interviews  
Interviewers test knowledge of window functions, partitioning, and performance considerations. Demonstrating how to derive lagged and rolling features in pure SQL shows ability to build efficient, scalable pipelines and to minimise data movement.  

## Related terms  
- **Window functions** – row‑level calculations that operate over a defined frame.  
- **Partitioning** – grouping rows for independent window calculations.  
- **CTEs (Common Table Expressions)** – reusable subqueries for incremental feature updates.  
- **Feature scaling** – normalising extracted values before model ingestion.  
- **Data quality checks** – ensuring no nulls or outliers corrupt window results.  

## Frequently asked questions  
### How do I handle missing values in lagged features?  
Use `COALESCE` or a `CASE` expression to replace nulls with a default, or apply `IGNORE NULLS` if supported.  

### What is the difference between `ROWS BETWEEN` and `RANGE BETWEEN`?  
`ROWS` counts physical rows; `RANGE` counts values based on the order column, useful for time‑based windows.  

### Can I compute a trend slope in SQL without a custom function?  
Yes, use `cov(ts, price) / var(ts)` within a window, or approximate with `sum((ts - avg(ts)) * (price - avg(price))) / sum((ts - avg(ts))^2)`.
