<?php

namespace App\Services\Ai;

use RuntimeException;

/** The provider said "too many requests" (HTTP 429), or we are still in the cool-down after one. */
class AiRateLimited extends RuntimeException
{
    public function __construct(public readonly int $retryAfter = 30)
    {
        parent::__construct("The AI provider is rate limiting requests. Try again in about {$retryAfter} seconds.");
    }
}
