---
title: SQL for federated learning data preparation
description: Learn how to partition data by client ID and compute local statistics in SQL for federated learning, with examples, interview relevance, and related concepts.
track: sql-data
updated: 2026-12-15
review: passed
---
Federated learning requires each client’s data to be isolated and processed locally before aggregation. In SQL, this is achieved by partitioning the dataset on the client identifier and applying aggregate functions within each partition. The result is a table of per‑client statistics that can be sent to a central server for model updates.  

## Explanation  
Partitioning in SQL is a window‑function feature that groups rows by a key while still allowing row‑level operations. The syntax `PARTITION BY client_id` creates virtual groups; aggregates such as `SUM`, `AVG`, or `COUNT` are then computed per group. The general form is:  

`SELECT client_id, SUM(value) OVER (PARTITION BY client_id) AS client_sum FROM table;`  

When combined with `GROUP BY`, the same effect can be achieved:  

`SELECT client_id, SUM(value) AS client_sum FROM table GROUP BY client_id;`  

The choice depends on whether you need other row‑level columns in the output.  

In federated settings, local statistics often include mean, variance, and sample size. For a client with observations x1, …, xn, the mean is `mean = (1/n) * sum(xi)` and the variance `var = (1/(n-1)) * sum((xi - mean)^2)`. SQL can compute these with window functions or nested subqueries.  

## Example  
Suppose a table `transactions` with columns `client_id`, `amount`, and `timestamp`.  

```sql
SELECT
    client_id,
    COUNT(*) AS n,
    AVG(amount) AS mean_amount,
    STDDEV_SAMP(amount) AS std_amount
FROM transactions
GROUP BY client_id;
```  

Result:  

| client_id | n | mean_amount | std_amount |
|-----------|---|-------------|------------|
| 101       | 5 | 120.4       | 15.2       |
| 102       | 3 | 98.7        | 8.4        |

These per‑client aggregates can be sent to the central server for weighted averaging during federated training.  

## Why it matters in interviews  
Interviewers for federated learning roles often ask how you would prepare data for local model updates. Demonstrating SQL partitioning and aggregation shows you understand data isolation, privacy, and efficient computation. It also signals familiarity with window functions, CTEs, and performance considerations in large‑scale training.  

## Related terms  
- **Window functions** – operations that compute aggregates over a sliding or fixed partition of rows.  
- **CTEs (Common Table Expressions)** – reusable query blocks useful for incremental feature updates.  
- **Data sharding** – physical distribution of data across nodes, often used with federated learning to host client data locally.  
- **Feature engineering** – transforming raw data into model‑ready features, often performed per client.  
- **Data quality checks** – ensuring consistency and completeness before aggregation.  
- **Online learning aggregations** – incremental updates to statistics as new data arrives.  

### Frequently asked questions  
#### What is the difference between `GROUP BY` and window functions for per‑client stats?  
`GROUP BY` collapses rows into one per client, suitable when only aggregated columns are needed. Window functions keep all original rows, allowing further per‑row processing while still computing group aggregates.  

#### How do I handle clients with very few records?  
Apply a minimum sample size filter (`HAVING COUNT(*) >= threshold`) or use regularisation techniques such as adding a prior to the mean estimate.  

#### Can I compute variance with a single SQL query?  
Yes, use `VAR_SAMP` or `STDDEV_SAMP` aggregates, or compute variance via `AVG(POWER(amount - AVG(amount) OVER (PARTITION BY client_id), 2))`. The latter uses a window function to avoid a second pass.
