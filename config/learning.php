<?php

return [
    // Target roles covered in v1.
    'roles' => [
        'ml_engineer' => 'ML Engineer',
        'ai_engineer' => 'AI / LLM Engineer',
        'data_scientist' => 'Data Scientist',
    ],

    'seniorities' => [
        'mid' => 'Mid-level',
        'senior' => 'Senior',
        'staff' => 'Staff / Lead',
    ],

    // How often each track comes up in interviews for each role (0-5).
    // ASSUMPTION: first-pass weights, to be tuned by a content reviewer.
    'track_weights' => [
        'ml-fundamentals' => ['ml_engineer' => 5, 'ai_engineer' => 3, 'data_scientist' => 5],
        'deep-learning' => ['ml_engineer' => 4, 'ai_engineer' => 4, 'data_scientist' => 2],
        'llm-genai' => ['ml_engineer' => 3, 'ai_engineer' => 5, 'data_scientist' => 2],
        'ml-coding' => ['ml_engineer' => 5, 'ai_engineer' => 3, 'data_scientist' => 3],
        'ml-system-design' => ['ml_engineer' => 5, 'ai_engineer' => 4, 'data_scientist' => 2],
        'mlops' => ['ml_engineer' => 4, 'ai_engineer' => 3, 'data_scientist' => 1],
        'stats-experimentation' => ['ml_engineer' => 2, 'ai_engineer' => 1, 'data_scientist' => 5],
        'sql-data' => ['ml_engineer' => 1, 'ai_engineer' => 1, 'data_scientist' => 5],
    ],

    // Streaks, heatmap and daily goal. Days are counted in this timezone (most learners are in India).
    'activity' => [
        'timezone' => env('ACTIVITY_TIMEZONE', 'Asia/Kolkata'),
        'daily_goal' => (int) env('ACTIVITY_DAILY_GOAL', 5),
    ],

    // Content studio: skills with fewer multiple-choice questions than this are flagged as thin.
    'content' => [
        'min_mcq' => 5,
        // A published lesson shorter than this is flagged as thin (and drafted by content:draft-lessons).
        'min_words' => (int) env('CONTENT_MIN_WORDS', 500),
    ],

    // Mock interview round types and the tracks each one draws from.
    'rounds' => [
        'ml_concepts' => ['label' => 'ML concepts', 'tracks' => ['ml-fundamentals', 'deep-learning'], 'roles' => ['ml_engineer', 'ai_engineer', 'data_scientist']],
        'ml_coding' => ['label' => 'ML coding (talk-through)', 'tracks' => ['ml-coding'], 'roles' => ['ml_engineer', 'ai_engineer', 'data_scientist']],
        'ml_system_design' => ['label' => 'ML system design', 'tracks' => ['ml-system-design', 'mlops'], 'roles' => ['ml_engineer', 'ai_engineer']],
        'llm_system_design' => ['label' => 'LLM system design', 'tracks' => ['llm-genai'], 'roles' => ['ai_engineer', 'ml_engineer']],
        'stats_product_case' => ['label' => 'Statistics and product case', 'tracks' => ['stats-experimentation', 'sql-data'], 'roles' => ['data_scientist']],
    ],

    'assessment' => [
        // Questions per skill in the diagnostic. 2 x 24 skills keeps it near 25-30 minutes.
        'questions_per_skill' => 2,
    ],

    'mock' => [
        'questions_per_round' => 3,
    ],

    // Readiness = mastery blend + recent mocks. ASSUMPTION: 70/30 split, 75 = ready.
    'readiness' => [
        'mastery_weight' => 0.7,
        'mock_weight' => 0.3,
        'ready_threshold' => 75,
    ],

    // Planning: estimated study hours to lift one skill from 0 to mastered.
    'hours_per_skill' => 3,
];
