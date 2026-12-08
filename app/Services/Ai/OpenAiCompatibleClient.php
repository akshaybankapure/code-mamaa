<?php

namespace App\Services\Ai;

use Illuminate\Http\Client\RequestException;
use Illuminate\Http\Client\Response;
use Illuminate\Support\Facades\Cache;
use Illuminate\Support\Facades\Http;
use RuntimeException;

/**
 * Talks to any provider that exposes an OpenAI-compatible /chat/completions endpoint.
 * The provider is chosen purely by config (AI_BASE_URL, AI_API_KEY, AI_MODEL), and the
 * generation settings come from config/ai.php too. Streams when enabled.
 *
 * Free tiers rate-limit hard, so a 429 starts a short shared cool-down: until it ends every
 * caller gets AiRateLimited at once (and falls back) instead of queueing more doomed requests.
 */
class OpenAiCompatibleClient implements AiClient
{
    public const COOLDOWN_KEY = 'ai:rate-limited-until';

    /**
     * @param  array{temperature?: float, max_completion_tokens?: int, top_p?: float, reasoning_effort?: ?string, stream?: bool}  $options
     */
    public function __construct(
        private ?string $baseUrl,
        private ?string $apiKey,
        private ?string $model,
        private int $timeout = 60,
        private array $options = [],
    ) {}

    public static function fromConfig(): self
    {
        return new self(
            config('ai.base_url'),
            config('ai.api_key'),
            config('ai.model'),
            (int) config('ai.timeout', 60),
            [
                'temperature' => config('ai.temperature'),
                'max_completion_tokens' => config('ai.max_completion_tokens'),
                'top_p' => config('ai.top_p'),
                'reasoning_effort' => config('ai.reasoning_effort'),
                'stream' => config('ai.stream'),
            ],
        );
    }

    public function enabled(): bool
    {
        return filled($this->baseUrl) && filled($this->apiKey) && filled($this->model);
    }

    public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
    {
        if (! $this->enabled()) {
            throw new RuntimeException('AI provider is not configured.');
        }
        if ($until = Cache::get(self::COOLDOWN_KEY)) {
            throw new AiRateLimited(max(1, (int) $until - time()));
        }

        $stream = (bool) ($this->options['stream'] ?? false);

        $payload = array_filter([
            'model' => $this->model,
            'messages' => $messages,
            'temperature' => $temperature ?? $this->options['temperature'] ?? null,
            'max_completion_tokens' => $maxTokens ?? $this->options['max_completion_tokens'] ?? null,
            'top_p' => $this->options['top_p'] ?? null,
            'reasoning_effort' => filled($this->options['reasoning_effort'] ?? null) ? $this->options['reasoning_effort'] : null,
            'stream' => $stream,
        ], fn ($v) => $v !== null);

        $response = Http::withToken($this->apiKey)
            ->acceptJson()
            ->timeout($this->timeout)
            ->withOptions(['stream' => $stream])
            // Retry blips and server errors, but not a 429: retrying straight away only burns more quota.
            ->retry(2, 500, fn ($e) => ! ($e instanceof RequestException && $e->response->status() === 429), throw: false)
            ->post(rtrim($this->baseUrl, '/').'/chat/completions', $payload);

        if ($response->status() === 429) {
            $wait = (int) min(max((int) $response->header('Retry-After') ?: (int) config('ai.cooldown_seconds', 30), 5), 300);
            Cache::put(self::COOLDOWN_KEY, time() + $wait, $wait);
            throw new AiRateLimited($wait);
        }
        if ($response->failed()) {
            throw new RuntimeException('AI request failed with status '.$response->status());
        }

        $text = $stream
            ? $this->readStream($response)
            : (string) $response->json('choices.0.message.content', '');

        return ReasoningFilter::strip($text);
    }

    /** Collect the content deltas from a server-sent events stream. */
    private function readStream(Response $response): string
    {
        $body = $response->toPsrResponse()->getBody();
        $buffer = '';
        $text = '';

        while (true) {
            $eof = $body->eof();
            $buffer .= $eof ? "\n" : $body->read(8192);

            while (($nl = strpos($buffer, "\n")) !== false) {
                $line = trim(substr($buffer, 0, $nl));
                $buffer = substr($buffer, $nl + 1);

                if (! str_starts_with($line, 'data:')) {
                    continue;
                }

                $data = trim(substr($line, 5));
                if ($data === '[DONE]') {
                    return $text;
                }

                $event = json_decode($data, true);
                if (! is_array($event)) {
                    continue;
                }
                if (isset($event['error'])) {
                    throw new RuntimeException('AI stream error: '.($event['error']['message'] ?? 'unknown'));
                }

                // Only the answer; separate reasoning fields (delta.reasoning) are ignored.
                $text .= (string) ($event['choices'][0]['delta']['content'] ?? '');
            }

            if ($eof) {
                return $text;
            }
        }
    }
}
