---
title: SQL window functions cheat sheet
description: A concise cheat sheet covering SQL window functions—ROW_NUMBER, RANK, DENSE_RANK, LAG/LEAD, running totals, moving averages, frame types, and when to use...
track: sql-data
updated: 2026-12-08
review: passed
---
SQL window functions let you compute values across a set of rows related to the current row without collapsing the result set. This sheet summarises syntax, typical patterns, and interview‑style examples you need to recall quickly.  

## Core ranking functions  

| Function | Purpose | Syntax pattern | Typical use |
|----------|---------|----------------|-------------|
| `ROW_NUMBER()` | Unique sequential number per partition, ordered | `ROW_NUMBER() OVER (PARTITION BY col1 ORDER BY col2 DESC)` | Pick top‑N rows per group |
| `RANK()` | Same rank for ties, gaps after ties | `RANK() OVER (PARTITION BY col1 ORDER BY col2)` | Leaderboard with gaps |
| `DENSE_RANK()` | Same rank for ties, no gaps | `DENSE_RANK() OVER (PARTITION BY col1 ORDER BY col2)` | Continuous ranking for ties |

**Rules of thumb**  
- Use `ROW_NUMBER()` when you need a deterministic “first N” per group.  
- Use `RANK()` when you care about the ordinal position *including* gaps (e.g., Olympic medals).  
- Use `DENSE_RANK()` when you need consecutive ranks despite ties.  

**Example – Top 3 sales per region**  

```sql
SELECT region, salesperson, sales,
       ROW_NUMBER() OVER (PARTITION BY region ORDER BY sales DESC) AS rn
FROM sales
QUALIFY rn <= 3;   -- QUALIFY works in Snowflake; otherwise wrap in a subquery
```  

## Offset functions: LAG / LEAD  

| Function | Direction | Syntax | Common pattern |
|----------|-----------|--------|----------------|
| `LAG(col, offset, default)` | Look back | `LAG(revenue, 1, 0) OVER (PARTITION BY month ORDER BY day)` | Compute day‑over‑day change |
| `LEAD(col, offset, default)` | Look forward | `LEAD(price, 2) OVER (ORDER BY date)` | Forecast two days ahead |

**Use X when …**  
- You need to compare a row with its predecessor → `LAG`.  
- You need to compare with a future row (e.g., next transaction) → `LEAD`.  

**Running total with LAG**  

```sql
SELECT date,
       revenue,
       SUM(revenue) OVER (ORDER BY date ROWS UNBOUNDED PRECEDING) AS cum_rev
FROM daily;
```  

## Running totals and moving aggregates  

| Aggregate | Frame clause | Behaviour |
|-----------|--------------|-----------|
| Cumulative sum | `ROWS UNBOUNDED PRECEDING` | Includes all rows up to current |
| Moving average (N rows) | `ROWS BETWEEN N-1 PRECEDING AND CURRENT ROW` | Sliding window of fixed row count |
| Moving sum (time range) | `RANGE BETWEEN INTERVAL '7' DAY PRECEDING AND CURRENT ROW` | Based on value of ORDER BY column (usually a date) |

**Rules of thumb**  
- Prefer `ROWS` when the ordering column is not evenly spaced (irregular timestamps).  
- Use `RANGE` when you need a time‑based window and the ORDER BY column is numeric or date.  

**Example – 7‑day moving average of sales**  

```sql
SELECT sale_date,
       sales,
       AVG(sales) OVER (
         ORDER BY sale_date
         RANGE BETWEEN INTERVAL '6' DAY PRECEDING AND CURRENT ROW
       ) AS ma_7d
FROM daily_sales;
```  

## Frame specifications: ROWS vs RANGE  

| Clause | Meaning | When to choose |
|--------|---------|----------------|
| `ROWS BETWEEN a PRECEDING AND b FOLLOWING` | Counts *physical* rows | Data has irregular gaps, you need exact row count |
| `RANGE BETWEEN a PRECEDING AND b FOLLOWING` | Includes all rows whose ORDER BY value falls within the numeric/date interval | Values are continuous and you care about value distance, not row count |

**Pitfall**: `RANGE` with `ORDER BY` on a non‑numeric column (e.g., VARCHAR) is illegal in most DBMS.  

## PARTITION BY vs GROUP BY  

- `GROUP BY` collapses rows, producing one output row per group.  
- `PARTITION BY` defines the logical window for a window function but **does not** reduce row count.  

**Use X when …**  
- You need aggregated values *alongside* detail rows → `PARTITION BY`.  
- You need a summary table only → `GROUP BY`.  

**Interview pattern – Flag first purchase per customer**  

```sql
SELECT customer_id,
       purchase_date,
       CASE WHEN ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY purchase_date) = 1
            THEN 1 ELSE 0 END AS is_first
FROM purchases;
```  

## Classic interview queries  

| Problem | Window function(s) | Sketch solution |
|---------|--------------------|-----------------|
| Find employees with salary higher than the department average | `AVG(salary) OVER (PARTITION BY dept_id)` | `SELECT *, salary > dept_avg FROM (SELECT *, AVG(salary) OVER (PARTITION BY dept_id) AS dept_avg FROM emp) t` |
| Detect gaps in a sequence of dates per user | `LAG(date) OVER (PARTITION BY user_id ORDER BY date)` | `SELECT *, LAG(date) OVER (PARTITION BY user_id ORDER BY date) AS prev_date FROM t WHERE DATEDIFF(day, prev_date, date) > 1` |
| Compute cumulative conversion rate | `SUM(conversions) OVER (ORDER BY ts ROWS UNBOUNDED PRECEDING) / SUM(visits) OVER (ORDER BY ts ROWS UNBOUNDED PRECEDING)` | Single SELECT with two window sums |
| Rank products by quarter, then pick the best per quarter | `RANK() OVER (PARTITION BY quarter ORDER BY sales DESC)` + `QUALIFY rank = 1` | Compute quarter (e.g., `DATE_TRUNC('quarter', sale_date)`) and filter with QUALIFY or a subquery |

## Quick self-test  

- **Q1**: Which window function guarantees no gaps in ranking?  
  **A**: `DENSE_RANK()`.  
- **Q2**: How do you express a 30‑day rolling sum on a timestamp column?  
  **A**: `SUM(value) OVER (ORDER BY ts RANGE BETWEEN INTERVAL '29' DAY PRECEDING AND CURRENT ROW)`.  
- **Q3**: When should you use `ROWS UNBOUNDED PRECEDING`?  
  **A**: For a cumulative total that counts every preceding row regardless of value spacing.  
- **Q4**: What does `QUALIFY ROW_NUMBER() <= 5` do?  
  **A**: Keeps the first five rows per partition after the window calculation.  
- **Q5**: Can `PARTITION BY` be combined with `GROUP BY` in the same query?  
  **A**: Yes, typically in a subquery: `GROUP BY` first, then a window with `PARTITION BY`.  

## Frequently asked questions  

### How does `RANGE BETWEEN` handle duplicate ORDER BY values?  
`RANGE` includes **all** rows whose ORDER BY value falls inside the interval. If several rows share the same timestamp, they are either all included or all excluded together, which can produce larger-than-expected windows. Use `ROWS` when you need strict row counts.

### Why does `LAG(col, 1)` sometimes return NULL even though a previous row exists?  
If the window’s `PARTITION BY` separates the rows, the first row of each partition has no predecessor, so `LAG` returns the default (NULL if omitted). Ensure the partition key matches the logical grouping you need.

### Can window functions be nested?  
Yes, you can reference a window function inside another window expression, but most DBMS require the inner function to be materialised in a subquery or CTE first. Direct nesting like `SUM(ROW_NUMBER() ...) OVER (...)` is not allowed.

### Is there a performance difference between `QUALIFY` and wrapping the window query in a subquery?  
`QUALIFY` is syntactic sugar (supported in Snowflake, BigQuery). It pushes the filter to the same execution stage as the window calculation, often yielding the same plan as an explicit subquery. In databases without `QUALIFY`, a subquery is required.
