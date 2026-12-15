---
title: SQL data preprocessing for imbalanced classification
description: Learn how to handle class imbalance in SQL using sampling, weighting, and stratified sampling before model training, with code examples and interview relevance
track: sql-data
updated: 2026-12-15
review: passed
---
PAGE:  
Imbalanced classification occurs when one class dominates the target distribution.  
SQL preprocessing addresses this by sampling minority examples, assigning weights, or creating stratified splits directly in the database, reducing the need for post‑processing in the ML framework.  

## Explanation  
Sampling techniques in SQL can be implemented with window functions or CTEs.  
For example, to undersample the majority class to a 1:1 ratio, one can use `ROW_NUMBER()` over a partition by class and keep only the first `k` rows:  

```
SELECT *
FROM (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY target ORDER BY RANDOM()) AS rn
  FROM data
) t
WHERE rn <= k;
```  

Weighting assigns a multiplicative factor to each row in the loss function.  
If `w_i` is the weight for row *i*, the weighted loss for a binary cross‑entropy model is  

```
weighted_loss = - Σ_i w_i [ y_i log(p_i) + (1-y_i) log(1-p_i) ]
```  

Stratified sampling ensures each split preserves the class proportion.  
A common SQL pattern uses `NTILE(n)` to split the data into *n* folds while maintaining the target distribution:  

```
SELECT *, NTILE(5) OVER (PARTITION BY target ORDER BY RANDOM()) AS fold
FROM data;
```  

These techniques keep the data pipeline within the database, leveraging its parallelism and avoiding data movement.  

## Example  
Suppose a table `transactions` with columns `id`, `amount`, `fraud` (0/1).  
The fraud class is 2 % of the data.  
To create a 1:1 balanced training set:  

```python
WITH majority AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY fraud ORDER BY RANDOM()) AS rn
  FROM transactions
  WHERE fraud = 0
),
minority AS (
  SELECT *
  FROM transactions
  WHERE fraud = 1
)
SELECT *
FROM majority
WHERE rn <= (SELECT COUNT(*) FROM minority)
UNION ALL
SELECT *
FROM minority;
```

The result contains all fraud cases and an equal number of non‑fraud cases.  

## Why it matters in interviews  
Interviewers often ask how you handle class imbalance in large datasets.  
Demonstrating SQL‑based sampling shows you can preprocess efficiently at scale.  
Weighting and stratification illustrate understanding of model training nuances and data‑splitting best practices.  

## Related terms  
- **Class weighting** – assigning higher loss weights to minority samples.  
- **Oversampling** – duplicating minority records to balance classes.  
- **Undersampling** – discarding majority records to achieve balance.  
- **Stratified split** – partitioning data while preserving class ratios.  
- **SMOTE** – synthetic minority oversampling, typically done in Python.  
- **Cost‑sensitive learning** – integrating misclassification costs into the objective.  

## Frequently asked questions  
### How do I ensure reproducibility when using RANDOM() in SQL?  
Use a seedable random function if the database supports it.  
In PostgreSQL, call `setseed(0.42)` before using `random()`.  
In MySQL, use `RAND(42)`.  
In SQL Server, use `RAND(42)`.  
SQLite’s `random()` is not seedable.  

### Can I apply weighting directly in SQL before training in scikit‑learn?  
Yes, add a `weight` column and pass it to `sklearn`’s `sample_weight` parameter.  

### What if the majority class is too large for memory?  
Use window functions with `PARTITION BY` and `ORDER BY` to stream a fixed number of rows per class, or perform incremental sampling with CTEs.
