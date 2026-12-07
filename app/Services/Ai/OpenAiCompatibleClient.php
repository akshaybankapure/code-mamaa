<?php

namespace App\Services\Ai;

use Illuminate\Support\Facades\Http;
use RuntimeException;

/**
 * Talks to any provider that exposes an OpenAI-compatible /chat/completions endpoint.
 * The provider is chosen purely by config (AI_BASE_URL, AI_API_KEY, AI_MODEL).
 */
class OpenAiCompatibleClient implements AiClient
{
    public function __construct(
        private ?string $baseUrl,
        private ?string $apiKey,
        private ?string $model,
        private int $timeout = 60,
    ) {}

    public function enabled(): bool
    {
        return filled($this->baseUrl) && filled($this->apiKey) && filled($this->model);
    }

    public function chat(array $messages, float $temperature = 0.3, int $maxTokens = 800): string
    {
        if (! $this->enabled()) {
            throw new RuntimeException('AI provider is not configured.');
        }

        $response = Http::withToken($this->apiKey)
            ->acceptJson()
            ->timeout($this->timeout)
            ->retry(2, 500, throw: false)
            ->post(rtrim($this->baseUrl, '/').'/chat/completions', [
                'model' => $this->model,
                'messages' => $messages,
                'temperature' => $temperature,
                'max_tokens' => $maxTokens,
            ]);

        if ($response->failed()) {
            throw new RuntimeException('AI request failed with status '.$response->status());
        }

        return trim((string) $response->json('choices.0.message.content', ''));
    }
}
