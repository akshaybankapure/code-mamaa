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
 * Free tiers rate-limit hard, so a 429 starts a short cool-down: until it ends every caller of
 * the same model gets AiRateLimited at once (and falls back) instead of queueing more doomed
 * requests. Limits are per model, so the cool-down is too: a bulk job on another model never
 * blocks the live features.
 */
class OpenAiCompatibleClient implements AiClient
{
    public const COOLDOWN_KEY = 'ai:rate-limited-until';

    /** Tokens this client instance has used so far, as the provider reports them. */
    private int $tokensUsed = 0;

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

    /** A copy that talks to another model (and optionally streams differently), e.g. for bulk jobs. */
    public function withModel(?string $model, ?bool $stream = null, ?string $reasoningEffort = null): static
    {
        $copy = clone $this;
        $copy->tokensUsed = 0;
        if (filled($model) && $model !== $this->model) {
            $copy->model = $model;
            // Reasoning settings are model-specific; another model may reject them.
            $copy->options['reasoning_effort'] = null;
        }
        if ($stream !== null) {
            $copy->options['stream'] = $stream;
        }
        if (filled($reasoningEffort)) {
            $copy->options['reasoning_effort'] = $reasoningEffort;
        }

        return $copy;
    }

    /** The model ids the provider offers (empty when it can't be asked). */
    public function availableModels(): array
    {
        if (! $this->enabled()) {
            return [];
        }
        $response = Http::withToken($this->apiKey)->acceptJson()->timeout(20)
            ->get(rtrim($this->baseUrl, '/').'/models');

        return $response->successful() ? array_values(array_filter(array_map(
            fn ($m) => is_array($m) ? ($m['id'] ?? null) : null,
            (array) $response->json('data', []),
        ))) : [];
    }

    public function tokensUsed(): int
    {
        return $this->tokensUsed;
    }

    public function model(): ?string
    {
        return $this->model;
    }

    public function cooldownKey(): string
    {
        return self::COOLDOWN_KEY.':'.$this->model;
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
        if ($until = Cache::get($this->cooldownKey())) {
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

        $response = $this->send($payload, $stream);
        if ($response->status() === 400 && isset($payload['reasoning_effort'])
            && str_contains(strtolower(self::errorMessage($response)), 'reasoning')) {
            // This model has no reasoning setting: ask once more without it.
            unset($payload['reasoning_effort']);
            $response = $this->send($payload, $stream);
        }

        if ($response->status() === 429) {
            $asked = (int) $response->header('Retry-After') ?: (int) config('ai.cooldown_seconds', 30);
            $wait = (int) min(max($asked, 5), 300);
            Cache::put($this->cooldownKey(), time() + $wait, $wait);
            // The exception carries the provider's own wait, so a bulk job can tell a per-minute
            // limit from a spent daily quota; the shared cool-down stays short either way.
            throw new AiRateLimited(max($asked, 1), self::errorMessage($response));
        }
        if ($response->failed()) {
            $detail = self::errorMessage($response);
            throw new RuntimeException('AI request failed with status '.$response->status().($detail ? ': '.$detail : ''));
        }

        $text = $stream
            ? $this->readStream($response)
            : (string) $response->json('choices.0.message.content', '');
        if (! $stream) {
            $this->tokensUsed += (int) $response->json('usage.total_tokens', 0);
        }
        if (trim($text) === '' && ! $stream && $response->json('choices.0.finish_reason') === 'length') {
            // Reasoning models can spend the whole token budget thinking and never answer.
            throw new RuntimeException('The model ran out of tokens before it answered. Allow more tokens or use a lower reasoning effort.');
        }

        return ReasoningFilter::strip($text);
    }

    private function send(array $payload, bool $stream): Response
    {
        return Http::withToken($this->apiKey)
            ->acceptJson()
            ->timeout($this->timeout)
            ->withOptions(['stream' => $stream])
            // Retry blips and server errors, but not 4xx: a 429 retried straight away only burns more quota.
            ->retry(2, 500, fn ($e) => ! ($e instanceof RequestException && $e->response->clientError()), throw: false)
            ->post(rtrim($this->baseUrl, '/').'/chat/completions', $payload);
    }

    private static function errorMessage(Response $response): string
    {
        try {
            $message = $response->json('error.message');
        } catch (\Throwable) {
            $message = null;
        }

        return mb_substr(is_string($message) ? $message : '', 0, 300);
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
