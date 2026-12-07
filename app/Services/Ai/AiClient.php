<?php

namespace App\Services\Ai;

interface AiClient
{
    /** True when a real model is configured; false means callers should use their offline fallback. */
    public function enabled(): bool;

    /**
     * Send a chat conversation and return the assistant's text.
     *
     * @param  array<int, array{role: string, content: string}>  $messages
     */
    public function chat(array $messages, float $temperature = 0.3, int $maxTokens = 800): string;
}
