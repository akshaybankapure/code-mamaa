<?php

return [
    // Any OpenAI-compatible chat completions endpoint, e.g. https://api.example.com/v1
    // Leave AI_API_KEY empty to run with the offline grader and interviewer.
    'base_url' => env('AI_BASE_URL'),
    'api_key' => env('AI_API_KEY'),
    'model' => env('AI_MODEL'),
    'timeout' => (int) env('AI_TIMEOUT', 60),

    // Generation settings sent with every request.
    'temperature' => (float) env('AI_TEMPERATURE', 0.6),
    'max_completion_tokens' => (int) env('AI_MAX_COMPLETION_TOKENS', 2048),
    'top_p' => (float) env('AI_TOP_P', 0.95),
    // Sent only when set; leave empty for models without reasoning controls.
    'reasoning_effort' => env('AI_REASONING_EFFORT', 'default'),
    'stream' => (bool) env('AI_STREAM', true),

    // After a 429 (provider rate limit), skip the provider for this long when it sends no Retry-After.
    // Live features use their offline fallback meanwhile. Free tiers hit this often.
    'cooldown_seconds' => (int) env('AI_COOLDOWN_SECONDS', 30),

    // AI tutor on lessons and coding problems. Kept lean: short history, capped replies, a daily quota per learner.
    'tutor' => [
        'max_tokens' => (int) env('AI_TUTOR_MAX_TOKENS', 1200),
        'daily_limit' => (int) env('AI_TUTOR_DAILY_LIMIT', 15),
        'history' => 6,
    ],

    // Admin content drafting (lessons and question suggestions). Admin-only, still capped per day.
    'content' => [
        'max_tokens' => (int) env('AI_CONTENT_MAX_TOKENS', 4000),
        'review_max_tokens' => (int) env('AI_CONTENT_REVIEW_MAX_TOKENS', 3000),
        'questions_max_tokens' => (int) env('AI_CONTENT_QUESTIONS_MAX_TOKENS', 2500),
        'daily_limit' => (int) env('AI_CONTENT_DAILY_LIMIT', 30),
    ],
];
