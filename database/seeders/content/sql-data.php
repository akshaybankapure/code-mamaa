<?php

return [
    'slug' => 'sql-data',
    'name' => 'SQL and data analysis',
    'description' => 'Joins, window functions and turning product questions into metrics.',
    'skills' => [
        [
            'slug' => 'sql-joins-aggregation',
            'name' => 'Joins and aggregation',
            'summary' => 'Inner vs outer joins, GROUP BY, HAVING and avoiding double counting.',
            'lesson' => [
                'title' => 'Joins that do not lie',
                'intuition' => "Most wrong SQL answers come from joins: an inner join silently drops rows without a match, and a one-to-many join silently multiplies rows so sums are inflated. Always ask what one row means before and after each join.",
                'key_points' => [
                    'INNER JOIN keeps matches only; LEFT JOIN keeps all left rows with NULLs for missing matches.',
                    'Filtering a LEFT JOIN\'s right table in WHERE turns it into an inner join; put it in ON instead.',
                    'WHERE filters rows before grouping; HAVING filters groups after aggregation.',
                    'COUNT(*) counts rows; COUNT(col) skips NULLs; COUNT(DISTINCT col) deduplicates.',
                    'Aggregate before joining one-to-many tables to avoid fan-out double counting.',
                ],
                'interview_angle' => '"Find users who signed up but never ordered" (LEFT JOIN ... WHERE o.id IS NULL) and "revenue per user, including users with zero" are near-certain questions.',
            ],
            'mcq' => [
                [1, 'Which join returns all rows from the left table, even without a match?', ['INNER JOIN', 'LEFT JOIN', 'CROSS JOIN', 'SELF JOIN'], 1, 'Unmatched right-side columns become NULL.'],
                [2, 'What is the difference between WHERE and HAVING?', ['No difference', 'WHERE filters rows before aggregation; HAVING filters groups after aggregation', 'HAVING is faster', 'WHERE only works with joins'], 1, 'HAVING can reference aggregates like COUNT(*).'],
                [3, 'You LEFT JOIN users to orders and then add WHERE orders.status = \'paid\'. What happens to users with no orders?', ['They are kept with NULLs', 'They are dropped, because NULL status fails the WHERE condition', 'They are duplicated', 'The query errors'], 1, 'Move the condition into the ON clause to keep them.'],
            ],
            'explain' => [
                [1, 'How would you write a query for total revenue per user, including users who never ordered, and what mistakes would you avoid?', [
                    ['point' => 'LEFT JOIN from users to orders', 'keywords' => ['left join']],
                    ['point' => 'GROUP BY user and SUM revenue', 'keywords' => ['group by', 'sum']],
                    ['point' => 'COALESCE nulls to zero', 'keywords' => ['coalesce', 'ifnull', 'zero', 'null']],
                    ['point' => 'Avoid filtering in WHERE or fan-out double counting', 'keywords' => ['where', ' on ', 'double count', 'fan-out', 'fan out', 'duplicate']],
                ]],
            ],
        ],
        [
            'slug' => 'window-functions',
            'name' => 'Window functions',
            'summary' => 'ROW_NUMBER, RANK, LAG and running totals for analytical queries.',
            'lesson' => [
                'title' => 'Window functions in one page',
                'intuition' => "Window functions compute a value for each row using a set of related rows, without collapsing them like GROUP BY does. They answer \"top N per group\", \"change since last period\" and \"running total\" questions cleanly.",
                'key_points' => [
                    'Syntax: func() OVER (PARTITION BY ... ORDER BY ... [frame]).',
                    'ROW_NUMBER gives unique ranks; RANK leaves gaps after ties; DENSE_RANK does not.',
                    'LAG/LEAD read previous/next rows: day-over-day change, time between events.',
                    'SUM(...) OVER (ORDER BY day) gives running totals; add ROWS BETWEEN 6 PRECEDING AND CURRENT ROW for a 7-day window.',
                    'Window results cannot be filtered in WHERE; wrap the query in a CTE and filter outside.',
                ],
                'interview_angle' => '"Second-highest salary per department" and "7-day rolling active users" are classics. Explain why you chose ROW_NUMBER vs DENSE_RANK for ties.',
            ],
            'mcq' => [
                [1, 'Which function returns the previous row\'s value within a partition?', ['LEAD', 'LAG', 'FIRST', 'PREV'], 1, 'LAG looks back; LEAD looks forward.'],
                [2, 'Salaries are 100, 90, 90, 80. What does DENSE_RANK() (highest first) assign to 80?', ['3', '4', '2', '1'], 0, 'DENSE_RANK gives 1, 2, 2, 3 with no gaps.'],
                [3, 'Why can\'t you write WHERE ROW_NUMBER() OVER (...) = 1 directly?', ['ROW_NUMBER is deprecated', 'Window functions are evaluated after WHERE, so you filter them in an outer query or CTE', 'It only works with RANK', 'WHERE cannot use numbers'], 1, 'Logical query order: FROM → WHERE → GROUP BY → HAVING → window → SELECT → ORDER BY.'],
            ],
            'explain' => [
                [2, 'Explain how you would find each user\'s most recent order using SQL, and how ties would be handled.', [
                    ['point' => 'ROW_NUMBER (or RANK) partitioned by user', 'keywords' => ['row_number', 'rank', 'partition by']],
                    ['point' => 'Ordered by order date descending', 'keywords' => ['order by', 'desc']],
                    ['point' => 'Filter rank = 1 in an outer query or CTE', 'keywords' => ['cte', 'subquery', 'outer query', '= 1', 'with ']],
                    ['point' => 'Tie handling: ROW_NUMBER picks one, RANK keeps all, or add a tiebreaker column', 'keywords' => ['tie', 'tiebreak', 'dense_rank']],
                ]],
            ],
        ],
        [
            'slug' => 'product-metrics',
            'name' => 'Product metrics and analysis',
            'summary' => 'Defining success metrics, funnels and diagnosing metric changes.',
            'lesson' => [
                'title' => 'From product question to metric',
                'intuition' => "Data scientists are hired to answer fuzzy questions with numbers. A good metric reflects real user value, moves when the product improves and is hard to game. When a metric moves unexpectedly, work from the outside in: is the data right, is it seasonal, which segment moved, and what changed?",
                'key_points' => [
                    'North-star metric plus supporting input metrics and guardrails.',
                    'Funnels: measure step conversion to find where users drop off.',
                    'Diagnosing a drop: check data and logging, seasonality, external events, then segment (platform, country, new vs returning).',
                    'Ratio metrics can move because the numerator or the denominator changed; check both.',
                    'Mix shift (Simpson\'s paradox) can make every segment improve while the total falls.',
                ],
                'interview_angle' => '"Daily active users dropped 8% yesterday, what do you do?" Lead with a structured checklist and say which question you would answer first and why.',
            ],
            'mcq' => [
                [1, 'Which is the best first step when a key metric suddenly drops 20% overnight?', ['Roll back every release', 'Check whether the data pipeline or logging is broken', 'Run a new A/B test', 'Wait a month'], 1, 'Sudden large drops are often instrumentation issues.'],
                [2, 'Average order value rose, but total revenue fell. Which could explain it?', ['More orders were placed', 'Fewer, larger orders: order count fell faster than average value rose', 'The currency changed', 'Nothing can explain it'], 1, 'Revenue = orders × AOV; check both parts of a ratio.'],
                [3, 'Conversion improved in every country, yet global conversion fell. This is an example of:', ['Regression to the mean', 'Simpson\'s paradox through a shift in traffic mix toward low-converting countries', 'Sample ratio mismatch', 'Novelty effect'], 1, 'Changing segment weights can reverse the aggregate trend.'],
            ],
            'explain' => [
                [2, 'Weekly active users fell 10% last week. How would you investigate?', [
                    ['point' => 'Verify data, logging and definitions first', 'keywords' => ['logging', 'pipeline', 'data issue', 'instrumentation', 'definition', 'tracking']],
                    ['point' => 'Check seasonality, holidays or external events', 'keywords' => ['season', 'holiday', 'external', 'last year', 'week over week']],
                    ['point' => 'Segment by platform, region, user type', 'keywords' => ['segment', 'platform', 'country', 'region', 'new users', 'android', 'ios']],
                    ['point' => 'Look at internal changes: releases, experiments, marketing', 'keywords' => ['release', 'launch', 'experiment', 'marketing', 'deploy']],
                    ['point' => 'Funnel breakdown to locate the drop', 'keywords' => ['funnel', 'step', 'drop-off', 'drop off']],
                ]],
            ],
        ],
    ],
];
