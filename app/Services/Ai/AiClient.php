<?php

namespace App\Services\Ai;

interface AiClient
{
    /** True when a real model is configured; false means callers should use their offline fallback. */
    public function enabled(): bool;

    /**
     * Send a chat conversation and return the assistant's text (reasoning removed).
     * Temperature and token limit default to the configured values when null.
     *
     * @param  array<int, array{role: string, content: string}>  $messages
     */
    public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string;
}
