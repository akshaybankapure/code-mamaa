<?php

namespace App\Services\Ai;

use RuntimeException;

/** The provider said "too many requests" (HTTP 429), or we are still in the cool-down after one. */
class AiRateLimited extends RuntimeException
{
    public function __construct(public readonly int $retryAfter = 30, public readonly string $detail = '')
    {
        parent::__construct("The AI provider is rate limiting requests. Try again in about {$retryAfter} seconds.");
    }

    /** The provider's wait is long enough that the daily quota, not a per-minute limit, is spent. */
    public function quotaSpent(): bool
    {
        return $this->retryAfter > 600 || str_contains(strtolower($this->detail), 'per day');
    }
}
