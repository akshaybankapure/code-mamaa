---
title: Handling Missing Data with SQL Window and Conditional Logic
description: Learn how to impute, flag, and validate missing values using SQL window functions and CASE logic, with interview‑ready questions and answers for senior...
track: sql-data
updated: 2026-12-30
review: flagged
---
Missing‑value handling is a frequent topic for data engineers, ML engineers, and senior data scientists who build feature pipelines. Interviewers probe from basic syntax to designing robust, scalable preprocessing that feeds models. Use this page to rehearse concepts, practice coding on the spot, and understand what senior‑level answers should contain.  

## What interviewers are looking for  

- Clear definition of “missing” (NULL vs sentinel values) and its impact on model bias.  
- Correct use of `CASE`, `COALESCE`, and window functions (`LAG`, `LEAD`, `FIRST_VALUE`, `LAST_VALUE`) for imputation or flag creation.  
- Ability to choose between forward‑fill, backward‑fill, mean/median, and model‑based imputation, justifying trade‑offs.  
- Awareness of data‑quality checks and how to expose a “missing‑flag” feature to downstream models.  
- Design of scalable SQL that works on partitioned tables or incremental pipelines using CTEs.  

## Interview questions and answers  

### 1. What does a NULL value represent in SQL, and why must it be handled before model training?  
**Answer:** In SQL, NULL denotes the absence of a known value; it is not equal to any literal, including zero or an empty string. Most ML libraries treat NULL as NaN, which many algorithms cannot process directly, leading to errors or biased estimates if the algorithm silently drops rows. Therefore, we must either impute a sensible substitute or create an indicator feature that tells the model the value was missing.  

**Follow-up:** How would you test that your imputation does not introduce systematic bias?  

### 2. Show a simple query that creates a binary flag `is_missing` for a column `price`.  
**Answer:**  
```sql
SELECT
    *,
    CASE WHEN price IS NULL THEN 1 ELSE 0 END AS is_missing
FROM sales;
```  
The `CASE` expression evaluates each row; `1` marks missing values, enabling the model to learn patterns associated with missingness.  

**Follow-up:** How could you combine this flag with an imputed value in a single SELECT?  

### 3. Explain the difference between `COALESCE(price, 0)` and `CASE WHEN price IS NULL THEN 0 ELSE price END`.  
**Answer:** Both return 0 for NULL, but `COALESCE` can take multiple arguments and stops at the first non‑NULL, making it more concise for fallback chains. `CASE` is more expressive when the replacement depends on additional conditions, such as different defaults per category. Performance is comparable; choice is stylistic unless you need complex logic.  

**Follow-up:** When would you prefer `CASE` over `COALESCE` in a feature‑engineering pipeline?  

### 4. Write a window‑function query that forward‑fills missing `temperature` values within each `device_id` partition, ordered by `timestamp`.  
**Answer:**  
```sql
SELECT
    device_id,
    timestamp,
    temperature,
    COALESCE(
        temperature,
        LAST_VALUE(temperature) OVER (
            PARTITION BY device_id
            ORDER BY timestamp
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )
    ) AS temperature_filled
FROM sensor_readings;
```  
`LAST_VALUE` with a preceding frame returns the most recent non‑NULL temperature; `COALESCE` substitutes it when the current row is NULL.  

**Follow-up:** How would you modify the query to use backward‑fill instead?  

### 5. When is forward‑fill imputation inappropriate, and what alternative would you suggest?  
**Answer:** Forward‑fill assumes the missing value should inherit the last observed state, which is invalid for non‑monotonic variables (e.g., price, categorical codes) or when gaps span long periods, risking stale information. A better alternative is mean/median imputation per group, or model‑based imputation using regression or k‑NN. For time‑series with short gaps, linear interpolation (`AVG` of surrounding values) may be more realistic.  

**Follow-up:** Describe how you could implement linear interpolation with window functions.  

### 6. Demonstrate how to compute a group‑wise median to impute missing `salary` values, using a CTE.  
**Answer:**  
```sql
WITH medians AS (
    SELECT
        department,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY salary) AS med_salary
    FROM employees
    WHERE salary IS NOT NULL
    GROUP BY department
)
SELECT
    e.*,
    COALESCE(e.salary, m.med_salary) AS salary_imputed
FROM employees e
LEFT JOIN medians m USING (department);
```  
The CTE calculates the median per department; the `COALESCE` replaces NULL salaries with the appropriate median.  

**Follow-up:** How would you ensure this runs efficiently on a table with billions of rows?  

### 7. In a production pipeline, why might you store both the imputed value and a missing‑indicator column?  
**Answer:** Keeping the indicator preserves information about the original missingness, which can be predictive (e.g., missing credit scores often correlate with higher risk). The imputed value supplies a numeric placeholder for algorithms that cannot handle NULLs. By feeding both features, the model can learn whether the missingness itself carries signal while still receiving a valid numeric input.  

**Follow-up:** How could you verify that the indicator improves model performance?  

### 8. How can you use `LAG` and `LEAD` together to perform a bidirectional fill for missing values?  
**Answer:** Compute the nearest non‑NULL value before and after the current row, then choose the closer one:  
```sql
SELECT
    id,
    value,
    COALESCE(
        value,
        CASE
            WHEN prev IS NOT NULL AND next IS NOT NULL
                THEN CASE WHEN (timestamp - prev_ts) <= (next_ts - timestamp) THEN prev ELSE next END
            WHEN prev IS NOT NULL THEN prev
            ELSE next
        END
    ) AS value_filled
FROM (
    SELECT
        *,
        LAG(value) OVER (PARTITION BY grp ORDER BY ts) AS prev,
        LAG(ts)   OVER (PARTITION BY grp ORDER BY ts) AS prev_ts,
        LEAD(value) OVER (PARTITION BY grp ORDER BY ts) AS next,
        LEAD(ts)   OVER (PARTITION BY grp ORDER BY ts) AS next_ts
    FROM t
) sub;
```  
The inner query fetches nearest neighbours; the outer `CASE` selects the temporally closest.  

**Follow-up:** What are the performance implications of this pattern on large partitions?  

### 9. Design a scalable SQL step that flags rows with any missing critical feature among `age`, `income`, and `employment_status`, and writes the result to a staging table.  
**Answer:**  
```sql
INSERT INTO staging_features (user_id, age, income, employment_status, missing_flag)
SELECT
    user_id,
    COALESCE(age,    AVG(age)    OVER (PARTITION BY region))    AS age_imp,
    COALESCE(income, AVG(income) OVER (PARTITION BY region)) AS income_imp,
    COALESCE(employment_status, 'unknown')                  AS emp_imp,
    CASE
        WHEN age IS NULL OR income IS NULL OR employment_status IS NULL THEN 1
        ELSE 0
    END AS missing_flag
FROM raw_users
QUALIFY ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ingestion_ts DESC) = 1;
```  
`QUALIFY` (supported in Snowflake/BigQuery) keeps the latest record per user. Imputation uses regional averages; the flag captures any original missingness. The `INSERT` writes directly to the staging table for downstream model training.  

**Follow-up:** How would you adapt this for incremental updates using CTEs?  

### 10. Explain how you would test the correctness of a window‑based imputation routine on a sample dataset.  
**Answer:** Create a controlled test set where you deliberately inject NULLs at known positions. Run the imputation query and compare the filled values against the original known values using a checksum or row‑wise equality test. Additionally, verify that the missing‑indicator column matches the injected NULL pattern. Automate the test in a CI pipeline with assertions like `ASSERT COUNT(*) = 0 WHERE original IS NOT NULL AND imputed <> original`.  

**Follow-up:** What edge cases should the test cover?  

### 11. A senior data scientist asks you to provide a “missingness score” per feature that quantifies how often a column is NULL after partitioning by `country`. Sketch the SQL.  
**Answer:**  
```sql
SELECT
    country,
    feature,
    100.0 * SUM(CASE WHEN val IS NULL THEN 1 ELSE 0 END) / COUNT(*) AS missing_pct
FROM (
    SELECT country, 'age' AS feature, age AS val FROM users
    UNION ALL
    SELECT country, 'income', income FROM users
    UNION ALL
    SELECT country, 'signup_date', signup_date FROM users
) t
GROUP BY country, feature;
```  
The sub‑query unpivots the columns, then the outer aggregation computes the percentage of NULLs per `(country, feature)` pair, yielding a score useful for feature‑selection decisions.  

**Follow-up:** How could you store this metric for monitoring model drift?  

### 12. Discuss the trade‑offs between doing missing‑value handling in SQL versus in Python (e.g., pandas) for an ML pipeline.  
**Answer:** SQL handling pushes preprocessing to the data warehouse, reducing data movement and ensuring that downstream consumers receive a clean, consistent view. It scales with the warehouse’s parallel engine and can be versioned with migrations. However, SQL window functions can become complex and harder to debug, and some advanced imputation (e.g., iterative regression) is not feasible. Python offers richer libraries, easier experimentation, and tighter integration with model code, but incurs extra I/O and may duplicate logic across teams. A hybrid approach often works: basic flagging and simple fills in SQL, sophisticated model‑based imputation in Python.  

**Follow-up:** When would you recommend moving a Python imputation step back into SQL?  

## Red flags in answers  

- Claiming that `NULL = 0` or that imputation is always optional.  
- Suggesting to drop rows with any missing value without discussing impact on class balance or data leakage.  
- Using `AVG` on a column that contains outliers without mentioning robust alternatives (median, trimmed mean).  
- Providing window‑function syntax that is not portable (e.g., using `IGNORE NULLS` without checking database support).  
- Ignoring the need for a missing‑indicator feature when the model can learn from the imputed value alone.  
- Over‑engineering (e.g., building a full ML model inside SQL) when a simple imputation suffices.  
- Failing to mention performance considerations such as partitioning, CTE materialisation, or incremental updates.
