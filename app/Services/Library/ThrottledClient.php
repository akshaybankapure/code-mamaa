<?php

namespace App\Services\Library;

use App\Services\Ai\ReasoningFilter;
use Illuminate\Http\Client\ConnectionException;
use Illuminate\Http\Client\Response;
use Illuminate\Support\Facades\Http;
use RuntimeException;

/**
 * An OpenAI-compatible client for bulk generation on free plans. It reads the provider's
 * rate-limit headers (retry-after, x-ratelimit-remaining-* and x-ratelimit-reset-*) and waits
 * before a call that would go over the per-minute token or request budget, instead of firing
 * and backing off. When the provider asks to wait longer than $maxWait (a daily quota), it
 * throws QuotaExhausted so the run can stop and the next run carries on.
 */
class ThrottledClient
{
    private ?int $remainingTokens = null;

    private ?int $remainingRequests = null;

    private float $tokensResetAt = 0;

    private float $requestsResetAt = 0;

    public int $tokensUsed = 0;

    private string $lastLimitMessage = '';

    /** Limits the provider reported (per-minute tokens, daily requests), for the run log. */
    public array $limits = [];

    public int $calls = 0;

    /** @var (callable(string): void)|null */
    public $log = null;

    /** @var callable(float): void */
    private $sleeper;

    public function __construct(
        private string $baseUrl,
        private string $apiKey,
        private string $model,
        private ?string $reasoningEffort = null,
        private int $maxWait = 1200,
        private int $timeout = 600,
        ?callable $sleeper = null,
    ) {
        $this->sleeper = $sleeper ?? fn (float $s) => usleep((int) ($s * 1_000_000));
    }

    public static function fromConfig(?string $model = null, ?string $reasoningEffort = null): self
    {
        return new self(
            (string) config('ai.base_url'),
            (string) config('ai.api_key'),
            (string) ($model ?: config('ai.model')),
            // The app's own setting only applies to the app's model; another model gets none unless asked.
            $reasoningEffort ?? (filled(config('ai.reasoning_effort')) && (! $model || $model === config('ai.model')) ? config('ai.reasoning_effort') : null),
        );
    }

    public function enabled(): bool
    {
        return $this->baseUrl !== '' && $this->apiKey !== '' && $this->model !== '';
    }

    public function model(): string
    {
        return $this->model;
    }

    /**
     * @param  array<int, array{role: string, content: string}>  $messages
     */
    public function chat(array $messages, float $temperature, int $maxTokens, ?string $reasoningEffort = null): string
    {
        $prompt = (int) (mb_strlen(implode("\n", array_column($messages, 'content'))) / 3.5);
        // Free plans count prompt + max_completion_tokens against the per-minute limit and refuse
        // (413) a single request above it, so keep the completion cap inside that limit.
        $tpm = (int) ($this->limits['tokens per minute'] ?? 0);
        if ($tpm > 0) {
            $maxTokens = min($maxTokens, max(1000, $tpm - $prompt - 400));
        }

        for ($attempt = 1; ; $attempt++) {
            $estimate = $prompt + (int) ($maxTokens * 0.6);
            $this->waitForBudget($estimate);

            try {
                $response = Http::withToken($this->apiKey)->acceptJson()->timeout($this->timeout)
                    ->post(rtrim($this->baseUrl, '/').'/chat/completions', array_filter([
                        'model' => $this->model,
                        'messages' => $messages,
                        'temperature' => $temperature,
                        'max_completion_tokens' => $maxTokens,
                        'reasoning_effort' => ($reasoningEffort ?: $this->reasoningEffort) ?: null,
                        'stream' => false,
                    ], fn ($v) => $v !== null));
            } catch (ConnectionException $e) {
                if ($attempt >= 5) {
                    throw $e;
                }
                $this->pause(10 * $attempt, 'connection error');

                continue;
            }

            $this->calls++;
            $this->readHeaders($response);

            if ($response->status() === 429 || $response->status() === 503) {
                $wait = $this->retryAfter($response);
                // Keep the provider's explanation for the log, minus account identifiers (CI logs can be public).
                $this->lastLimitMessage = mb_substr(self::redact((string) $response->json('error.message', '')), 0, 300);
                if ($wait > $this->maxWait) {
                    throw new QuotaExhausted(sprintf('Rate limited for another %d minutes (%s).', ceil($wait / 60), $this->lastLimitMessage ?: 'likely the daily quota'));
                }
                if ($attempt >= 12) {
                    throw new QuotaExhausted('Still rate limited after 12 waits.');
                }
                $this->pause($wait, 'rate limit'.($this->lastLimitMessage ? ': '.$this->lastLimitMessage : ''));

                continue;
            }
            if ($response->status() === 413 && $attempt < 4
                && preg_match('/Limit (\d+), Requested (\d+)/', (string) $response->json('error.message', ''), $m)) {
                $maxTokens = max(1000, $maxTokens - ((int) $m[2] - (int) $m[1]) - 300);
                $this->limits['tokens per minute'] ??= $m[1];

                continue;
            }
            if ($response->failed()) {
                if ($response->serverError() && $attempt < 4) {
                    $this->pause(15 * $attempt, 'server error '.$response->status());

                    continue;
                }
                throw new RuntimeException('AI request failed with status '.$response->status().': '.mb_substr(self::redact((string) $response->json('error.message', '')), 0, 200));
            }

            $this->tokensUsed += (int) $response->json('usage.total_tokens', 0);
            $text = ReasoningFilter::strip((string) $response->json('choices.0.message.content', ''));
            if (trim($text) === '') {
                if ($attempt >= 3) {
                    throw new RuntimeException('The AI returned an empty reply.');
                }

                continue;
            }

            return $text;
        }
    }

    /** Sleep until the per-minute budget the last response reported covers this call. */
    private function waitForBudget(int $estimate): void
    {
        $now = microtime(true);
        if ($this->remainingRequests !== null && $this->remainingRequests < 1 && $this->requestsResetAt > $now) {
            $this->pause($this->requestsResetAt - $now + 0.5, 'request budget');
        }
        if ($this->remainingTokens !== null && $this->remainingTokens < $estimate && $this->tokensResetAt > $now) {
            $this->pause($this->tokensResetAt - $now + 0.5, "token budget ({$this->remainingTokens} left, ~{$estimate} needed)");
            $this->remainingTokens = null;
        }
    }

    private function readHeaders(Response $response): void
    {
        $now = microtime(true);
        $tokens = $response->header('x-ratelimit-remaining-tokens');
        $requests = $response->header('x-ratelimit-remaining-requests');
        foreach (['x-ratelimit-limit-tokens' => 'tokens per minute', 'x-ratelimit-limit-requests' => 'requests per day'] as $h => $label) {
            if ($response->header($h) !== '' && ! isset($this->limits[$label])) {
                $this->limits[$label] = $response->header($h);
                if ($this->log) {
                    ($this->log)("  provider limit: {$this->limits[$label]} {$label}");
                }
            }
        }
        if ($tokens !== '') {
            $this->remainingTokens = (int) $tokens;
            $this->tokensResetAt = $now + self::duration($response->header('x-ratelimit-reset-tokens'));
        }
        if ($requests !== '') {
            $this->remainingRequests = (int) $requests;
            $this->requestsResetAt = $now + self::duration($response->header('x-ratelimit-reset-requests'));
        }
    }

    private function retryAfter(Response $response): float
    {
        $retry = $response->header('retry-after');
        if (is_numeric($retry)) {
            return (float) $retry + 1;
        }
        $reset = self::duration($response->header('x-ratelimit-reset-tokens'));

        return $reset > 0 ? $reset + 1 : 20;
    }

    /** Remove account identifiers from provider messages (CI logs can be public). */
    public static function redact(string $message): string
    {
        return (string) preg_replace('/\b(org|proj|user)_[A-Za-z0-9]+/', '$1_…', $message);
    }

    /** Parse durations such as "7.66s", "2m59.56s", "1h2m3s" or "350ms" into seconds. */
    public static function duration(?string $value): float
    {
        if (! $value) {
            return 0;
        }
        if (is_numeric($value)) {
            return (float) $value;
        }
        preg_match_all('/([\d.]+)(ms|h|m|s)/', $value, $parts, PREG_SET_ORDER);
        $seconds = 0.0;
        foreach ($parts as [, $n, $unit]) {
            $seconds += (float) $n * ['h' => 3600, 'm' => 60, 's' => 1, 'ms' => 0.001][$unit];
        }

        return $seconds;
    }

    private function pause(float $seconds, string $why): void
    {
        $seconds = max(0.5, $seconds);
        if ($this->log && $seconds >= 3) {
            ($this->log)(sprintf('  waiting %ds (%s)', ceil($seconds), $why));
        }
        ($this->sleeper)($seconds);
    }
}
