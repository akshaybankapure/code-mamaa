---
title: SQL Aggregations for Causal Inference and Propensity Scores
description: Learn interview‑ready SQL techniques for building propensity scores, defining treatment‑control groups, and validating causal inference pipelines.
track: sql-data
updated: 2026-12-30
review: flagged
---
Observational‑study questions appear for data‑engineer, ML‑engineer, and senior data‑science roles. Junior interviews focus on basic joins and aggregations; senior rounds probe end‑to‑end causal pipelines, performance, and bias checks. Use this page to rehearse concepts, practice SQL snippets, and anticipate deeper follow‑ups.  

## What interviewers are looking for  

- Clear definition of propensity score and its role in reducing confounding.  
- Ability to translate logistic‑regression‑based score calculation into pure SQL using window functions or CTEs.  
- Correct construction of matched treatment‑control sets (e.g., nearest‑neighbor, caliper) with SQL aggregations.  
- Awareness of data‑quality checks (missingness, outliers) before score estimation.  
- Understanding of balance diagnostics (standardised mean differences, KS tests) and how to compute them in SQL.  
- Design thinking for scalability (partitioning, incremental updates) and reproducibility.  

## Interview questions and answers  

### 1. What is a propensity score and why is it useful in observational studies?  
A propensity score is the probability that a unit receives the treatment given its observed covariates, typically estimated with a logistic regression. By conditioning on the score—through matching, stratification, or weighting—we aim to balance covariates between treated and control groups, mimicking a randomized experiment and reducing confounding bias.  

**Follow-up:** How does propensity‑score weighting differ from matching in terms of variance and bias?  

### 2. Show a basic SQL query that computes a propensity score using a logistic‑regression‑style formula with pre‑computed coefficients.  
```python
WITH coeffs AS (
    SELECT covariate, coef FROM model_coefficients
),
scores AS (
    SELECT
        t.id,
        t.treatment,
        EXP(SUM(c.coef * t.[c.covariate])) /
        (1 + EXP(SUM(c.coef * t.[c.covariate]))) AS propensity
    FROM treatment_table t
    JOIN coeffs c ON t.[c.covariate] IS NOT NULL
    GROUP BY t.id, t.treatment
)
SELECT * FROM scores;
```  
The query multiplies each covariate by its coefficient, sums the linear predictor per row, applies the logistic transform, and returns a probability between 0 and 1.  

**Follow-up:** How would you handle categorical covariates encoded as one‑hot columns?  

### 3. Explain how to create a 1‑to‑1 nearest‑neighbor match on propensity scores using SQL window functions.  
First compute propensity scores, then rank potential controls for each treated unit by absolute score difference. Use `ROW_NUMBER()` partitioned by the treated id and ordered by the difference, selecting the first row as the match. Example:  

```sql
WITH ps AS ( … compute propensity … ),
pairs AS (
    SELECT
        t.id AS treated_id,
        c.id AS control_id,
        ROW_NUMBER() OVER (
            PARTITION BY t.id
            ORDER BY ABS(t.propensity - c.propensity)
        ) AS rn
    FROM ps t
    JOIN ps c ON t.treatment = 1 AND c.treatment = 0
    WHERE ABS(t.propensity - c.propensity) <= 0.05   -- caliper
)
SELECT treated_id, control_id
FROM pairs
WHERE rn = 1;
```  
The caliper limits matches to within 0.05 propensity units, improving balance.  

**Follow-up:** How would you enforce a control unit to be used at most once?  

### 4. What SQL checks would you run to ensure data quality before estimating propensity scores?  
Key checks include: (1) missingness per covariate (`COUNT(*) - COUNT(col)`) to decide imputation; (2) extreme outliers using percentile windows (`PERCENTILE_CONT(0.99) OVER ()`); (3) duplicate rows on the identifier; and (4) consistency of treatment coding (e.g., only 0/1). These can be scripted in a CTE chain and logged for audit.  

**Follow-up:** Which internal link explains window‑function patterns for such checks?  

### 5. How can you compute standardized mean differences (SMD) for each covariate after matching, directly in SQL?  
SMD = (mean_treated – mean_control) / pooled_std. In SQL:  

```sql
WITH stats AS (
    SELECT
        cov,
        AVG(CASE WHEN treatment = 1 THEN val END) AS mean_t,
        AVG(CASE WHEN treatment = 0 THEN val END) AS mean_c,
        STDDEV_POP(CASE WHEN treatment = 1 THEN val END) AS sd_t,
        STDDEV_POP(CASE WHEN treatment = 0 THEN val END) AS sd_c
    FROM matched_data
    GROUP BY cov
)
SELECT
    cov,
    (mean_t - mean_c) /
    SQRT( (sd_t*sd_t + sd_c*sd_c) / 2 ) AS smd
FROM stats;
```  
Values below 0.1 typically indicate good balance.  

**Follow-up:** How would you visualise SMD trends across propensity‑score quintiles?  

### 6. Describe a strategy to update propensity scores incrementally when new rows arrive, without recomputing the whole table.  
Store the model coefficients in a reference table. When a batch of new records is inserted, use a CTE that selects only those rows, applies the same logistic formula (as in Q2), and appends the results to the propensity table. Optionally, create a materialised view that unions historic and new scores, and schedule a nightly refresh to recompute the model if covariate distributions drift. This pattern follows the “incremental feature updates” approach.  

**Follow-up:** What are the trade‑offs of nightly full retraining versus incremental scoring?  

### 7. Suppose your matched sample shows residual imbalance on a key covariate. What SQL‑based remedies can you apply?  
You can (a) tighten the caliper and re‑run the nearest‑neighbor query; (b) switch to many‑to‑one matching with a weight column (`COUNT(*) OVER (PARTITION BY treated_id)`); or (c) add a propensity‑score stratification layer, grouping units into quintiles and performing within‑stratum matching. All can be expressed with additional `GROUP BY` or window clauses.  

**Follow-up:** How would you test whether the new matching improved balance?  

### 8. Write a SQL query that calculates the average treatment effect on the treated (ATT) using the matched pairs from Q3.  
```sql
WITH matched AS ( … nearest‑neighbor query … ),
outcomes AS (
    SELECT
        m.treated_id,
        t.outcome AS y_treated,
        c.outcome AS y_control
    FROM matched m
    JOIN outcomes_table t ON t.id = m.treated_id
    JOIN outcomes_table c ON c.id = m.control_id
)
SELECT AVG(y_treated - y_control) AS ATT
FROM outcomes;
```  
The ATT is the mean difference in outcomes between each treated unit and its matched control.  

**Follow-up:** How would you obtain a confidence interval for ATT using SQL only?  

### 9. How can you use SQL window functions to perform propensity‑score stratification (e.g., quintiles) and estimate treatment effects within each stratum?  
First assign each unit to a quintile based on its propensity rank:  

```sql
WITH ps AS ( … ),
strata AS (
    SELECT *,
        NTILE(5) OVER (ORDER BY propensity) AS quintile
    FROM ps
)
SELECT
    quintile,
    AVG(CASE WHEN treatment = 1 THEN outcome END) -
    AVG(CASE WHEN treatment = 0 THEN outcome END) AS effect
FROM strata
GROUP BY quintile;
```  
The query yields a stratum‑specific treatment effect; a weighted average across strata gives the overall ATT.  

**Follow-up:** What bias might remain if covariate distributions differ within a stratum?  

### 10. Discuss how you would scale propensity‑score computation to billions of rows using SQL partitioning or sharding.  
Store the raw table partitioned by a high‑cardinality key (e.g., date or user_id hash). Compute coefficients once, then run the propensity calculation in parallel across partitions, using `INSERT INTO ... SELECT` with the same CTE logic. If the database supports distributed execution (e.g., BigQuery, Redshift), leverage `DISTSTYLE KEY` or `HASH` distribution on the join key to minimise data movement. After scoring, write results to a clustered table on the propensity column to accelerate subsequent matching queries.  

**Follow-up:** How would you verify that partitioned computation yields identical scores to a single‑node run?  

### 11. A senior data‑science interview asks you to design a reusable SQL pipeline for causal inference that includes data ingestion, quality checks, propensity scoring, matching, and balance reporting. Outline the high‑level architecture.  
Start with an ingestion CTE that normalises raw tables (`JOIN` on reference dimensions). Follow with a data‑quality CTE that flags missing or outlier values (link to [Data Quality Checks in SQL for ML](/library/concepts/sql-data-quality-checks/)). Next, compute propensity scores in a CTE using stored coefficients. Use a matching CTE (nearest‑neighbor with caliper) that outputs a matched_id map. Then a balance CTE that calculates SMD for each covariate. Finally, a reporting view that unions ATT, stratum effects, and balance metrics. Each stage is materialised as a view or table, allowing incremental refreshes and audit trails.  

**Follow-up:** Which internal link would help you explain window‑function feature engineering in this pipeline?  

### 12. Explain how you would test for overlap (common support) between treatment and control propensity distributions using only SQL.  
Create histograms of propensity scores for treated and control groups using `WIDTH_BUCKET` or `NTILE`. Then compute the proportion of buckets where both groups have non‑zero counts. If any bucket contains only treated or only control units, overlap is violated. Example:  

```sql
SELECT bucket,
       SUM(CASE WHEN treatment = 1 THEN 1 END) AS treated_cnt,
       SUM(CASE WHEN treatment = 0 THEN 1 END) AS control_cnt
FROM (
    SELECT propensity,
           WIDTH_BUCKET(propensity, 0, 1, 10) AS bucket,
           treatment
    FROM ps
) sub
GROUP BY bucket
HAVING treated_cnt = 0 OR control_cnt = 0;
```  
An empty result set indicates full overlap.  

**Follow-up:** What remedial steps would you take if overlap is insufficient?  

### 13. How can you incorporate inverse‑probability‑of‑treatment‑weighting (IPTW) directly in a SQL aggregation to estimate the average treatment effect?  
After computing propensity `p`, define weight `w = treatment/p + (1‑treatment)/(1‑p)`. Then compute weighted outcome means:  

```sql
SELECT
    SUM(treatment * outcome / propensity) / SUM(treatment / propensity) AS treated_mean,
    SUM((1-treatment) * outcome / (1-propensity)) / SUM((1-treatment) / (1-propensity)) AS control_mean,
    treated_mean - control_mean AS ATE
FROM ps;
```  
The difference of weighted means yields the IPTW estimate of the average treatment effect.  

**Follow-up:** What diagnostics would you run to detect extreme weights?  

### 14. A production system must recompute propensity scores daily as new covariate data arrives. What SQL pattern ensures minimal downtime and consistency?  
Use a staging table: insert new raw rows into `raw_staging`, run the scoring CTE to produce `propensity_new`, then atomically swap tables (`ALTER TABLE propensity RENAME TO propensity_old; ALTER TABLE propensity_new RENAME TO propensity;`). Wrap the swap in a transaction to guarantee that downstream queries always see a complete, consistent view. This pattern aligns with the “incremental feature updates” concept.  

**Follow-up:** How would you archive old scores for audit purposes?  

### 15. Critically evaluate the limitations of performing causal inference entirely in SQL versus using a statistical language like R or Python.  
SQL excels at data preparation, large‑scale aggregation, and reproducible pipelines, but it lacks built‑in optimisation routines for flexible propensity‑model fitting (e.g., non‑linear splines, regularisation) and advanced diagnostics (e.g., bootstrapped confidence intervals). Complex matching algorithms (optimal matching, genetic matching) are cumbersome in set‑based SQL. Therefore, a hybrid approach—SQL for scalable preprocessing and a statistical environment for model estimation and inference—often yields the best trade‑off between performance and methodological rigor.  

**Follow-up:** When might a pure‑SQL approach be acceptable in a production causal‑analysis workflow?  

## Red flags in answers  

- Claiming that a single SQL `JOIN` can replace a full logistic regression without acknowledging model‑fit steps.  
- Ignoring missing‑data handling; suggesting to drop rows outright.  
- Providing vague “match on propensity” statements without specifying calipers, nearest‑neighbor logic, or duplicate‑control constraints.  
- Overlooking balance diagnostics; stating that matching automatically guarantees unbiased estimates.  
- Suggesting the use of `GROUP BY` alone for nearest‑neighbor matching, which does not respect distance minimisation.  
- Failing to mention scalability concerns (partitioning, sharding) for large observational datasets.  
- Mixing up ATT with ATE or reporting unweighted mean differences after weighting.  
- Declaring that SQL can compute confidence intervals without describing resampling or analytic variance formulas.
