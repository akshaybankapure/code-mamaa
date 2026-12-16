---
title: Feature engineering with SQL joins and aggregations
description: Learn how to build derived features with SQL joins, group‑by, and window functions, and why these techniques matter in ML interviews.
track: sql-data
updated: 2026-12-15
review: passed
---
Feature engineering in relational databases involves creating new columns that summarise or transform existing data so that downstream models can learn from richer signals. The process typically uses joins to combine tables, group‑by to aggregate rows, and window functions to compute running statistics, all while preserving data quality and scalability.  

## Explanation  
Joins connect rows from two or more tables on a key. A **left join** keeps all rows from the left table and appends matching rows from the right, filling nulls when no match exists. A **inner join** returns only rows where keys match in both tables. In feature engineering, the choice of join type determines whether the feature is mandatory or optional for each entity.  

Group‑by aggregates rows that share a key. The aggregate function `sum(col)` or `avg(col)` is applied to each group, producing a single value per group. When combined with a join, the aggregated values can be merged back to the original table, creating per‑entity features such as total spend or average rating. Window functions extend this by computing aggregates over a sliding window defined by `OVER (PARTITION BY key ORDER BY time)`, allowing features like moving averages or rank‑based metrics without collapsing rows.  

## Example  
Suppose we have `orders(order_id, user_id, amount, order_date)` and `users(user_id, signup_date)`.  
```sql
-- First compute per‑order rolling sums, then aggregate per user
WITH order_roll AS (
  SELECT
    u.user_id,
    o.order_id,
    o.amount,
    o.order_date,
    SUM(o.amount) OVER (
      PARTITION BY u.user_id
      ORDER BY o.order_date
      ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS three_day_sum
  FROM users u
  LEFT JOIN orders o ON u.user_id = o.user_id
)
SELECT
  user_id,
  COUNT(order_id) AS num_orders,
  SUM(amount) AS total_spent,
  AVG(amount) AS avg_order,
  MAX(three_day_sum) AS three_day_sum
FROM order_roll
GROUP BY user_id;
```
The query produces per‑user features: total orders, total spend, average order value, and a rolling three‑order spend (the maximum of the three‑row window).  

## Why it matters in interviews  
Interviewers test whether you can translate business questions into SQL that produces clean, scalable features. Understanding join semantics prevents accidental data loss or duplication. Mastery of group‑by and window functions shows you can engineer both aggregate and time‑aware features efficiently, a critical skill for production ML pipelines.  

## Related terms  
- **SQL window functions** – functions that operate over a frame of rows without collapsing them.  
- **CTEs (Common Table Expressions)** – temporary named result sets that simplify complex joins and aggregations.  
- **Data normalisation** – organising tables to minimise redundancy, affecting join strategy.  
- **Feature scaling** – transforming numeric features to a common scale before modelling.  
- **Data quality checks** – validating assumptions like null handling or duplicate removal.  

## Frequently asked questions  
### How do I handle missing values when joining?  
Use `COALESCE` or `CASE` to replace nulls with defaults, or filter them out with `WHERE` clauses.  

### When should I use a window function instead of a group‑by?  
Use a window function when you need per‑row statistics that depend on neighbouring rows, such as moving averages or cumulative sums.  

### Can I compute features for millions of rows efficiently?  
Yes, by leveraging indexed joins, partitioning, and incremental CTEs. See [Using CTEs for Incremental Feature Updates](/library/concepts/sql-ctes-incremental-features/).
