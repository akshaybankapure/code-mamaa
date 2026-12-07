<?php

return [
    // Any OpenAI-compatible chat completions endpoint, e.g. https://api.example.com/v1
    'base_url' => env('AI_BASE_URL'),
    'api_key' => env('AI_API_KEY'),
    'model' => env('AI_MODEL'),
    'timeout' => (int) env('AI_TIMEOUT', 60),
];
