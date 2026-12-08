---
title: A/B testing interview questions and answers
description: Learn the key A/B testing concepts senior data scientists need for interviews, with 12 detailed Q&A covering design, metrics, power, and common pitfalls.
track: stats-experimentation
updated: 2026-12-08
review: passed
---
Data scientist, ML engineer, and growth‑engineer roles often probe A/B testing depth from basic hypothesis framing to full‑stack experiment design. Use this page to rehearse concise answers, anticipate follow‑ups, and spot red‑flags that interviewers watch for.

## What interviewers are looking for
- Clear articulation of null vs. alternative hypothesis and business metric alignment.  
- Ability to compute and reason about statistical power, sample size, and Type I/II errors.  
- Understanding of confidence intervals, p‑value interpretation, and the dangers of optional stopping (peeking).  
- Awareness of practical guardrails: novelty effects, network spillovers, and metric leakage.  
- Skill in diagnosing failed experiments and proposing corrective designs.

## Interview questions and answers

### 1. What is the null hypothesis in a typical A/B test, and why is it important?
**Answer:** The null hypothesis states that the treatment has no effect on the primary metric compared with control, i.e., the difference in means is zero. It provides a baseline for statistical testing; rejecting it (with a low p‑value) suggests a statistically significant lift. Framing the null correctly ensures the test answers the business question and avoids testing irrelevant effects.  
**Follow-up:** How would you formulate the alternative hypothesis for a one‑sided test?

### 2. How do you choose an appropriate primary metric for an experiment?
**Answer:** Select a metric that directly reflects the business goal, is sensitive to the treatment, and can be measured reliably at the user level. It should have low variance and be free from contamination (e.g., avoid using downstream metrics that may be affected by external factors). Often a combination of a primary conversion rate and a secondary engagement metric is used to triangulate impact.  
**Follow-up:** What guardrails would you put in place to detect metric leakage?

### 3. Explain statistical power and how you would calculate the required sample size.
**Answer:** Power is the probability of correctly rejecting the null when a true effect of a specified size exists (1 – β). To compute sample size, specify the minimum detectable effect (MDE), baseline conversion, desired power (commonly 80 %), and significance level (α = 0.05). Then use the formula for two‑proportion tests or a power‑analysis library such as `statsmodels.stats.power.NormalIndPower`. The result gives the number of users per variant needed to detect the MDE.  
**Follow-up:** How does variance in the metric affect the required sample size?

### 4. What is a confidence interval, and how does it differ from a p‑value?
**Answer:** A confidence interval (CI) provides a range of plausible values for the true effect size at a chosen confidence level (e.g., 95 %). Unlike a p‑value, which only tells whether the observed effect is unlikely under the null, a CI conveys both magnitude and uncertainty, allowing stakeholders to assess practical significance. If the CI excludes zero, the result is statistically significant at the corresponding α.  
**Follow-up:** How would you report a CI for a lift expressed as a percentage?

### 5. Describe the problem of “peeking” during an A/B test and how to avoid it.
**Answer:** Peeking refers to checking results before the planned sample size is reached and potentially stopping early if significance appears. This inflates the Type I error rate because each interim look adds a chance of a false positive. To avoid it, use a pre‑registered analysis plan with either a fixed sample size or an alpha‑spending approach (e.g., O’Brien‑Fleming boundaries) that adjusts the significance threshold for interim looks.  
**Follow-up:** What statistical method would you use for sequential testing?

### 6. How would you detect and mitigate a novelty effect in an experiment?
**Answer:** A novelty effect occurs when users temporarily respond positively to a new feature, inflating early lift that later regresses. Detect it by plotting the metric over time and looking for a spike that decays. Mitigation strategies include extending the experiment duration to cover the decay period, using a “ramp‑up” cohort to isolate early adopters, or applying a time‑weighted analysis that discounts the first few days.  
**Follow-up:** How would you adjust the sample size calculation if you expect a novelty decay?

### 7. Explain network effects and why they complicate A/B testing.
**Answer:** Network effects arise when a user’s outcome depends on the treatment status of other users (e.g., social sharing, recommendation algorithms). This violates the SUTVA assumption of independent treatment effects, leading to biased estimates if users are randomly assigned but interact across groups. To handle them, use cluster randomisation, graph‑aware assignment, or instrumental‑variable approaches that model spillovers.  
**Follow-up:** Give an example of a metric that is particularly vulnerable to network spillover.

### 8. You run an experiment and the p‑value is 0.07, but the observed lift is 12 %. How would you interpret the result?
**Answer:** A p‑value of 0.07 exceeds the conventional 0.05 threshold, so we fail to reject the null at that level. However, the 12 % lift may still be practically important, especially if the confidence interval excludes zero or is narrow. I would report the effect size, its CI, and discuss statistical power—perhaps the test was under‑powered for the observed MDE. A follow‑up experiment with larger sample size could confirm the finding.  
**Follow-up:** What would you do if the CI is wide and includes both negative and positive values?

### 9. Design an A/B test to evaluate a new recommendation algorithm that personalises the home page. Include hypothesis, metric, sample size, and guardrails.
**Answer:**  
- **Hypothesis:** Personalised home‑page recommendations increase weekly active users (WAU) by at least 5 % compared with the baseline algorithm.  
- **Metric:** Primary metric = WAU per 1,000 users; secondary = average session length.  
- **Sample size:** Assuming baseline WAU = 200, MDE = 5 %, α = 0.05, power = 0.8, the required per‑variant size ≈ 150 k users (computed via two‑proportion power analysis).  
- **Guardrails:** Monitor bounce rate (to catch negative UX), novelty decay (track metric weekly), and network spillover (users may see recommendations shared via social feed, so assign at the account level).  
- **Analysis plan:** Fixed horizon of 4 weeks, pre‑registered CI reporting, and optional early‑stopping boundaries using O’Brien‑Fleming.  
**Follow-up:** How would you handle users who are part of multiple experiments simultaneously?

### 10. An experiment shows a statistically significant lift, but the metric’s variance is unusually high. What could be causing this, and how would you investigate?
**Answer:** High variance may stem from heterogeneous user behaviour, outliers, or metric leakage (e.g., bot traffic). I would segment the data by user cohorts (new vs. returning, geography) to identify variance drivers, apply robust statistics (trimmed mean), and check for data quality issues such as duplicate IDs. Additionally, I would verify that the metric is measured at the same granularity for both variants to rule out instrumentation bugs.  
**Follow-up:** What statistical test would you use to compare variances between groups?

### 11. How do you perform a power analysis for a metric that follows a Poisson distribution, such as count of clicks per session?
**Answer:** For Poisson‑distributed counts, the variance equals the mean, so we can use a rate‑ratio test. Specify the baseline rate λ₀, the desired relative lift δ, α, and power. Then apply the formula for two‑sample Poisson tests or use `statsmodels.stats.power.PoissonPower` with the appropriate parameters. The resulting sample size ensures sufficient power to detect the rate change.  
**Follow-up:** How would over‑dispersion affect this calculation?

### 12. You notice that the treatment group’s conversion rate improves, but the revenue per user drops. How should you proceed?
**Answer:** This signals a metric trade‑off; higher conversion may be attracting low‑value users or encouraging discount usage. I would examine secondary metrics (average order value, churn) to understand the underlying behaviour, run a segmentation analysis to see which user groups drive the revenue dip, and possibly redesign the experiment to optimise a composite metric (e.g., revenue‑adjusted conversion). Communicating both effects to stakeholders is essential before deciding on rollout.  
**Follow-up:** What composite metric could balance conversion and revenue?

## Red flags in answers
- Claiming a p‑value “proves” a hypothesis without mentioning the null or Type I error.  
- Ignoring the need for a pre‑registered analysis plan and suggesting ad‑hoc significance thresholds.  
- Stating that a larger lift always outweighs a higher p‑value, without discussing power or confidence intervals.  
- Overlooking SUTVA and suggesting simple randomisation when network effects are present.  
- Providing vague numbers (e.g., “a few thousand users”) instead of demonstrating how to compute sample size.  
- Dismissing novelty or metric leakage as unlikely without proposing diagnostic checks.
