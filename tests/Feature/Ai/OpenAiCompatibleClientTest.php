<?php

namespace Tests\Feature\Ai;

use App\Services\Ai\AiClient;
use App\Services\Ai\AiRateLimited;
use App\Services\Ai\OpenAiCompatibleClient;
use App\Services\Ai\ReasoningFilter;
use Illuminate\Http\Client\Request;
use Illuminate\Support\Facades\Http;
use Tests\TestCase;

class OpenAiCompatibleClientTest extends TestCase
{
    private function configure(bool $stream = true): void
    {
        config([
            'ai.base_url' => 'https://api.groq.test/openai/v1',
            'ai.api_key' => 'test-key',
            'ai.model' => 'qwen/qwen3.8-27b',
            'ai.temperature' => 0.6,
            'ai.max_completion_tokens' => 2048,
            'ai.top_p' => 0.95,
            'ai.reasoning_effort' => 'default',
            'ai.stream' => $stream,
        ]);
        $this->app->forgetInstance(AiClient::class);
    }

    private function sse(array $chunks): string
    {
        $out = '';
        foreach ($chunks as $c) {
            $out .= 'data: '.json_encode(['choices' => [['delta' => ['content' => $c]]]])."\n\n";
        }

        return $out."data: [DONE]\n\n";
    }

    public function test_streams_from_the_configured_provider_with_the_configured_settings(): void
    {
        $this->configure();
        Http::fake(['api.groq.test/*' => Http::response($this->sse(['<think>', 'let me think', '</think>', "\n\nHello", ' there']), 200, ['Content-Type' => 'text/event-stream'])]);

        $reply = app(AiClient::class)->chat([['role' => 'user', 'content' => 'Hi']]);

        $this->assertSame('Hello there', $reply);
        Http::assertSent(function (Request $r) {
            return $r->url() === 'https://api.groq.test/openai/v1/chat/completions'
                && $r->hasHeader('Authorization', 'Bearer test-key')
                && $r['model'] === 'qwen/qwen3.8-27b'
                && $r['temperature'] === 0.6
                && $r['max_completion_tokens'] === 2048
                && $r['top_p'] === 0.95
                && $r['reasoning_effort'] === 'default'
                && $r['stream'] === true;
        });
    }

    public function test_non_streaming_mode_reads_the_message_and_strips_reasoning(): void
    {
        $this->configure(stream: false);
        Http::fake(['api.groq.test/*' => Http::response(['choices' => [['message' => ['content' => '<think>hmm</think>{"score":70}']]]])]);

        $this->assertSame('{"score":70}', app(AiClient::class)->chat([['role' => 'user', 'content' => 'Hi']]));
    }

    public function test_errors_raise_so_callers_fall_back(): void
    {
        $this->configure();
        Http::fake(['api.groq.test/*' => Http::response(['error' => ['message' => 'bad key']], 401)]);

        $this->expectException(\RuntimeException::class);
        app(AiClient::class)->chat([['role' => 'user', 'content' => 'Hi']]);
    }

    public function test_a_429_starts_a_shared_cool_down_without_retrying(): void
    {
        $this->configure();
        Http::fake(['api.groq.test/*' => Http::response(['error' => ['message' => 'rate limited']], 429, ['Retry-After' => '42'])]);

        try {
            app(AiClient::class)->chat([['role' => 'user', 'content' => 'Hi']]);
            $this->fail('expected AiRateLimited');
        } catch (AiRateLimited $e) {
            $this->assertSame(42, $e->retryAfter);
        }
        Http::assertSentCount(1); // no immediate retries that burn quota

        // While cooling down, callers fail fast without calling the provider.
        $this->expectException(AiRateLimited::class);
        try {
            app(AiClient::class)->chat([['role' => 'user', 'content' => 'Again']]);
        } finally {
            Http::assertSentCount(1);
            cache()->forget(OpenAiCompatibleClient::COOLDOWN_KEY.':qwen/qwen3.8-27b');
        }
    }

    public function test_cool_down_is_per_model_so_bulk_jobs_never_block_the_live_app(): void
    {
        $this->configure(stream: true);
        Http::fake(['api.groq.test/*' => Http::sequence()
            ->push(['error' => ['message' => 'Rate limit reached on tokens per day']], 429, ['Retry-After' => '3600'])
            ->push(['choices' => [['message' => ['content' => 'live reply']]]])]);
        $bulk = app(AiClient::class)->withModel('other/model', stream: false);

        try {
            $bulk->chat([['role' => 'user', 'content' => 'Draft']]);
            $this->fail('expected a rate limit');
        } catch (AiRateLimited $e) {
            $this->assertTrue($e->quotaSpent());
            $this->assertSame(3600, $e->retryAfter);
        }
        Http::assertSent(fn (Request $r) => $r['model'] === 'other/model' && $r['stream'] === false);

        $live = app(AiClient::class)->withModel(null, stream: false);
        $this->assertSame('live reply', $live->chat([['role' => 'user', 'content' => 'Hi']]));
        cache()->forget($bulk->cooldownKey());
    }

    public function test_a_model_without_a_reasoning_setting_is_asked_again_without_it(): void
    {
        $this->configure(stream: false);
        Http::fake(['api.groq.test/*' => Http::sequence()
            ->push(['error' => ['message' => '`reasoning_effort` is not supported with this model']], 400)
            ->push(['choices' => [['message' => ['content' => 'answer']]]])]);

        $this->assertSame('answer', app(AiClient::class)->chat([['role' => 'user', 'content' => 'Hi']]));
        Http::assertSentCount(2);
        Http::assertSent(fn (Request $r) => ! isset($r['reasoning_effort']));
    }

    public function test_stream_error_event_raises(): void
    {
        $this->configure();
        Http::fake(['api.groq.test/*' => Http::response('data: '.json_encode(['error' => ['message' => 'overloaded']])."\n\n", 200)]);

        $this->expectException(\RuntimeException::class);
        app(AiClient::class)->chat([['role' => 'user', 'content' => 'Hi']]);
    }

    public function test_disabled_without_a_key(): void
    {
        config(['ai.api_key' => null]);

        $this->assertFalse(OpenAiCompatibleClient::fromConfig()->enabled());
    }

    public function test_reasoning_filter_handles_partial_tags(): void
    {
        $this->assertSame('Answer', ReasoningFilter::strip("<think>a</think>\nAnswer"));
        $this->assertSame('Answer', ReasoningFilter::strip('stray reasoning</think>Answer'));
        $this->assertSame('Answer', ReasoningFilter::strip('Answer<think>cut off mid-thought'));
        $this->assertSame('Plain', ReasoningFilter::strip('Plain'));
    }
}
