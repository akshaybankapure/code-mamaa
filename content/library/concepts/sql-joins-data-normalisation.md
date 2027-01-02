---
title: SQL Joins and Data Normalisation for Model Input
description: Learn how SQL join types and normalization levels shape data quality, feature creation, and model performance, with examples and interview tips.
track: sql-data
updated: 2026-12-22
review: passed
---
What it is and why it matters: SQL joins combine tables so that raw relational data can be turned into a flat feature set, while data normalization (both schema‑level and feature‑level) controls redundancy, scale, and bias. Together they determine whether a model sees clean, consistent inputs or noisy, duplicated signals that degrade accuracy.  

## Intuition  

Think of a relational database as a set of Lego bricks. Each table stores a specific attribute of an entity (customer, transaction, product). A join is the process of snapping the bricks together to build a complete picture of a single observation that will become a training row.  

Normalization is the design principle that decides how many bricks you keep separate. First‑normal form (1NF) removes repeating groups, second‑normal form (2NF) moves attributes that depend on a subset of a key, and third‑normal form (3NF) eliminates transitive dependencies. In feature engineering, “normalisation” often refers to scaling numeric columns to comparable ranges (min‑max, z‑score). Both levels aim to avoid duplicated information and to keep the model’s learning dynamics stable.  

## How it works  

### Join mechanics  

| Join type | Row‑preservation rule | Typical use for ML |
|-----------|----------------------|--------------------|
| INNER     | Keep rows that match in **both** tables | Base feature table when every observation must have a label |
| LEFT      | Keep all rows from the left table, fill missing right‑side columns with NULL | Preserve all training instances even if some auxiliary data is missing |
| RIGHT     | Symmetric to LEFT | Rarely needed; useful when the auxiliary table is the primary observation set |
| FULL OUTER| Keep rows from **both** tables, NULL‑fill where no match | Create a superset for data‑quality audits or when merging two label sources |
| CROSS     | Cartesian product (every left row with every right row) | Only for generating interaction features deliberately (e.g., all user‑item pairs) |

The SQL syntax is `SELECT … FROM A JOIN B ON A.key = B.key`. The join condition can be composite, e.g. `ON A.user_id = B.user_id AND A.date = B.date`.  

### Normalisation forms  

1. **1NF** – each cell holds an atomic value; no arrays or delimited strings.  
2. **2NF** – every non‑key column fully depends on the whole primary key; move partial dependencies to separate tables.  
3. **3NF** – no transitive dependencies; columns depend only on the key, not on other non‑key columns.  

Applying these forms before joins reduces the chance of **many‑to‑many** matches that explode row counts.  

### Feature‑level normalisation  

After the join, numeric columns are often rescaled:  

- **Min‑max**: `x_norm = (x - min) / (max - min)` → range [0,1]  
- **Z‑score**: `x_std = (x - μ) / σ` → mean 0, variance 1  

These formulas are applied per column, usually after handling missing values (e.g., impute with median).  

### Step‑by‑step pipeline  

1. **Identify entity** (e.g., `customer_id`) that will become the model’s row key.  
2. **Design schema** in 3NF to avoid duplicate attributes.  
3. **Write joins** starting from the primary entity table, adding LEFT joins for optional enrichments.  
4. **Detect many‑to‑many** joins; if they appear, aggregate the “many” side first (SUM, AVG, COUNT) using a sub‑query or CTE.  
5. **Impute NULLs** produced by LEFT joins (COALESCE, CASE).  
6. **Scale numeric columns** with the chosen normalisation technique.  
7. **Export** the flat table to CSV/Parquet for downstream training.  

## Worked example  

Suppose we have three tables:

```sql
-- customers
customer_id | signup_date | country
------------+-------------+---------
1           | 2022-01-10  | US
2           | 2022-02-15  | CA
3           | 2022-03-05  | US

-- orders
order_id | customer_id | amount | order_date
--------+-------------+--------+-----------
101     | 1           | 120.0  | 2022-04-01
102     | 1           | 80.0   | 2022-04-15
103     | 2           | 45.0   | 2022-05-03

-- churn_labels (1 = churned, 0 = active)
customer_id | churned
------------+---------
1           | 0
2           | 1
3           | 0
```

Goal: a training row per customer with total spend, average order amount, order count, and churn label.

```sql
WITH order_agg AS (
    SELECT
        customer_id,
        COUNT(*)               AS order_cnt,
        SUM(amount)            AS total_spend,
        AVG(amount)            AS avg_spend
    FROM orders
    GROUP BY customer_id
)
SELECT
    c.customer_id,
    c.signup_date,
    c.country,
    COALESCE(o.order_cnt, 0)   AS order_cnt,
    COALESCE(o.total_spend, 0) AS total_spend,
    COALESCE(o.avg_spend, 0)   AS avg_spend,
    l.churned
FROM customers c
LEFT JOIN order_agg o
    ON c.customer_id = o.customer_id
LEFT JOIN churn_labels l
    ON c.customer_id = l.customer_id;
```

Result (before scaling):

| customer_id | signup_date | country | order_cnt | total_spend | avg_spend | churned |
|------------|-------------|---------|-----------|------------|-----------|---------|
| 1          | 2022-01-10  | US      | 2         | 200.0      | 100.0     | 0 |
| 2          | 2022-02-15  | CA      | 1         | 45.0       | 45.0      | 1 |
| 3          | 2022-03-05  | US      | 0         | 0.0        | 0.0       | 0 |

Now apply z‑score scaling in Python:

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('customer_features.csv')
numeric = ['order_cnt', 'total_spend', 'avg_spend']
scaler = StandardScaler()
df[numeric] = scaler.fit_transform(df[numeric])
print(df.head())
```

The scaled columns now have mean≈0 and std≈1, ready for a logistic regression or tree‑based model.  

## When to use it and trade‑offs  

| Situation                               | Recommended join + normalisation | Trade‑off |
|----------------------------------------|----------------------------------|-----------|
| Small, well‑structured dataset (< 1 M rows) | INNER joins, full 3NF, min‑max scaling | Simpler pipeline, but loses rows with missing auxiliary data |
| Sparse enrichments (many NULLs)        | LEFT joins + imputation, z‑score | Retains all instances, risk of bias from imputed defaults |
| High‑cardinality many‑to‑many (e.g., clicks per user) | Aggregate first in CTE, then LEFT join | Prevents row explosion, but aggregates may hide rare patterns |
| Real‑time feature serving                | Pre‑joined denormalised table, min‑max stored as lookup | Fast inference, but higher storage and maintenance cost |
| Feature interaction generation          | CROSS join or explicit cartesian product in a sub‑query | Captures all pairwise combos, but quadratic row growth can be prohibitive |

## Common mistakes  

1. **Joining on non‑unique keys** – leads to duplicate rows and inflated counts. Always verify primary‑key constraints or aggregate first.  
2. **Forgetting NULL handling** – LEFT joins produce NULLs; downstream scaling functions may treat them as NaN and drop the row. Use `COALESCE` or explicit imputation.  
3. **Mixing schema normalisation with feature scaling** – applying min‑max before aggregating can produce inconsistent ranges across batches. Scale after the final flat table is built.  
4. **Using CROSS joins unintentionally** – a missing join condition creates a Cartesian product, exploding data size and training time.  
5. **Assuming one‑to‑one joins guarantee no duplication** – composite keys can still cause many‑to‑many if any component is not unique.  

## How interviewers test this  

*Typical prompt*: “You have a `users` table, an `events` table, and a `labels` table. Explain how you would prepare a training set for churn prediction, covering joins, handling missing data, and feature scaling.”  

A strong answer should:  

1. State the primary entity (`users`) and why it drives the row key.  
2. Describe using a LEFT join to `events` after aggregating events per user in a CTE (COUNT, SUM, AVG).  
3. Mention a LEFT join to `labels` to keep all users, handling missing labels if needed.  
4. Explain NULL imputation (e.g., `COALESCE(event_cnt,0)`).  
5. Outline scaling (z‑score after the flat table).  

*Follow‑up questions*:  

- “What if a user has millions of events? How would you avoid a blow‑up?” – Expect discussion of pre‑aggregation or window functions.  
- “How does 3NF help you avoid duplicate features?” – Look for explanation of transitive dependencies.  
- “When would you prefer a FULL OUTER join?” – Answer: when reconciling two label sources or auditing data completeness.  

## Frequently asked questions  

### How do I detect a many‑to‑many join before executing it?  
Check the uniqueness of the join key(s) in **both** tables involved. For a join on `A.key = B.key`, run:

```sql
SELECT COUNT(*)        AS total_rows,
       COUNT(DISTINCT key) AS distinct_keys
FROM A;
```

and the same query on `B`.  
If `total_rows` > `distinct_keys` in **either** table, that side is not unique, meaning the join can produce a many‑to‑many relationship. For composite keys, include all columns that form the join condition in the `COUNT(DISTINCT …)` expression. When a many‑to‑many is identified, aggregate the “many” side first (e.g., using `GROUP BY`) before joining.  

### Should I normalise categorical columns with joins?  
No. Keep them as IDs or one‑hot encode after the join. Normalisation formulas apply only to numeric continuous features.  

### Is min‑max scaling always safe for tree‑based models?  
Tree models are invariant to monotonic transformations, so scaling is optional. However, scaling can still help with regularisation or when mixing tree outputs with linear models.  

### When is a FULL OUTER join useful for ML pipelines?  
When you need to compare two independent label sources, or when you must generate a data‑quality report that lists rows present in one source but missing in the other.  

### Can window functions replace joins for feature creation?  
Window functions can compute rolling aggregates without a separate aggregation CTE, but they still operate on a single table. For combining distinct entities, a join is required. See the [SQL window functions cheat sheet](/library/cheat-sheets/sql-window-functions/) for syntax.  

---  

By mastering join types, respecting database normalisation, and applying appropriate feature scaling, you turn relational data into a high‑quality, model‑ready matrix while keeping pipelines efficient and auditable.
