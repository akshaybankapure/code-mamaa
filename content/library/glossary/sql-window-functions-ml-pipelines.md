---
title: SQL window functions in machine‑learning pipelines
description: Learn how SQL window functions aggregate features across partitions, key for ML pipelines and interview questions on analytic functions
track: sql-data
updated: 2026-12-15
review: passed
---
SQL window functions compute aggregate values over a defined frame of rows without collapsing the result set, enabling per‑row feature engineering such as running totals, percentiles, or lagged values. They are essential for deriving features that depend on the context of each record, like a user’s cumulative spend or a product’s moving average sales.  

## Explanation  
Window functions operate on a *window* defined by `PARTITION BY` and `ORDER BY` clauses. For each row, the function evaluates over the window frame, which can be the entire partition (`RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`) or a sliding window (`ROWS BETWEEN 2 PRECEDING AND CURRENT ROW`). The result is returned alongside the original row, preserving row count.  

A common pattern is a cumulative sum:  
`SUM(sales) OVER (PARTITION BY customer_id ORDER BY order_date) AS cumulative_sales`  
This yields, for each order, the total sales up to that date for the same customer.  

## Example  
```sql
SELECT
  customer_id,
  order_date,
  amount,
  SUM(amount) OVER (PARTITION BY customer_id ORDER BY order_date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total
FROM orders
ORDER BY customer_id, order_date;
```  
Result: each row shows the running total of `amount` per `customer_id`.  

## Why it matters in interviews  
Interviewers often ask to compute per‑user aggregates or lagged features without group‑by, testing knowledge of window syntax and frame semantics. Demonstrating efficient use of `PARTITION BY` and `ORDER BY` shows understanding of performance implications and data‑pipeline design.  

## Related terms  
- **Aggregation** – collapsing rows into a single summary per group.  
- **CTE (Common Table Expression)** – reusable subquery, useful for incremental window calculations.  
- **Sliding window pattern** – moving window over ordered data, often used for time‑series features.  
- **Feature scaling** – normalising window‑derived features before model ingestion.  
- **Data quality checks** – using window functions to detect outliers or missing sequences.  
- **Cross‑validation splits** – generating fold indices with window functions.  

## Frequently asked questions  
### What is the difference between `RANGE` and `ROWS` in window frames?  
`RANGE` defines the frame by logical values (e.g., all rows with the same order_date), while `ROWS` defines it by physical row count. `RANGE` can include duplicates of the current row value; `ROWS` strictly counts rows.  

### Can window functions replace GROUP BY in all cases?  
No. Window functions preserve row count, so they are ideal for per‑row features but not for summarising data into fewer rows. Use `GROUP BY` when you need a single aggregate row per group.  

### How do window functions affect query performance?  
They require sorting and may scan the entire partition. Proper indexing on the `ORDER BY` columns and limiting the frame size (e.g., `ROWS BETWEEN 3 PRECEDING AND CURRENT ROW`) can reduce cost. Use explain plans to verify.
