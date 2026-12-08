<?php

namespace Tests\Feature\Learning;

use App\Models\DsaProblem;
use App\Models\User;
use App\Services\Ai\AiClient;
use Database\Seeders\ContentSeeder;
use Database\Seeders\DsaSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use RuntimeException;
use Tests\TestCase;

class TutorTest extends TestCase
{
    use RefreshDatabase;

    public array $sent = [];

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed([ContentSeeder::class, DsaSeeder::class]);
    }

    private function fakeAi(?string $reply = 'Think of it like this.', bool $fail = false): void
    {
        $test = $this;
        $this->app->instance(AiClient::class, new class($test, $reply, $fail) implements AiClient
        {
            public function __construct(private $test, private ?string $reply, private bool $fail) {}

            public function enabled(): bool
            {
                return true;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                $this->test->sent[] = ['messages' => $messages, 'max' => $maxTokens];
                if ($this->fail) {
                    throw new RuntimeException('provider down');
                }

                return $this->reply;
            }
        });
    }

    public function test_lesson_tutor_is_grounded_in_the_lesson_and_capped(): void
    {
        $this->fakeAi();
        config(['ai.tutor.max_tokens' => 700]);
        $user = User::factory()->onboarded()->create();
        $history = array_fill(0, 10, ['role' => 'user', 'content' => 'earlier']);

        $this->actingAs($user)->postJson('/tutor/lessons/bias-variance', ['mode' => 'simpler', 'history' => $history])
            ->assertOk()->assertJsonPath('reply', 'Think of it like this.')->assertJsonPath('offline', false);

        $call = $this->sent[0];
        $this->assertSame(700, $call['max']);
        $this->assertSame('system', $call['messages'][0]['role']);
        $this->assertStringContainsString('Bias', $call['messages'][0]['content']);
        $this->assertCount(1 + 6 + 1, $call['messages']); // system + last 6 history + ask
    }

    public function test_dsa_tutor_never_gives_away_unsolved_solutions(): void
    {
        $this->fakeAi();
        $problem = DsaProblem::where('is_published', true)->first();
        $user = User::factory()->onboarded()->create();

        $this->actingAs($user)->postJson("/tutor/dsa/{$problem->slug}", ['mode' => 'review', 'code' => 'return 1', 'language' => 'python'])->assertOk();
        $system = $this->sent[0]['messages'][0]['content'];
        $this->assertStringContainsString('NOT solved', $system);
        $this->assertStringContainsString('return 1', end($this->sent[0]['messages'])['content']);
    }

    public function test_offline_fallbacks_when_ai_is_missing_or_fails(): void
    {
        $user = User::factory()->onboarded()->create();
        $problem = DsaProblem::where('is_published', true)->first();

        $this->actingAs($user)->postJson('/tutor/lessons/bias-variance', ['mode' => 'interview'])
            ->assertOk()->assertJsonPath('offline', true)->assertJsonFragment(['offline' => true]);
        $this->actingAs($user)->postJson("/tutor/dsa/{$problem->slug}", ['mode' => 'hint'])
            ->assertOk()->assertJsonPath('offline', true);

        $this->fakeAi(fail: true);
        $this->actingAs($user)->postJson('/tutor/lessons/bias-variance', ['mode' => 'example'])->assertOk()->assertJsonPath('offline', true);

        // A free-tier rate limit gets a friendly "busy" answer, not an error.
        $this->app->instance(AiClient::class, new class implements AiClient
        {
            public function enabled(): bool
            {
                return true;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                throw new \App\Services\Ai\AiRateLimited(30);
            }
        });
        $reply = $this->actingAs($user)->postJson('/tutor/lessons/bias-variance', ['mode' => 'example'])
            ->assertOk()->assertJsonPath('offline', true)->json('reply');
        $this->assertStringStartsWith('The AI tutor is busy right now', $reply);
    }

    public function test_validation_and_daily_quota(): void
    {
        $this->fakeAi();
        config(['ai.tutor.daily_limit' => 2]);
        $user = User::factory()->onboarded()->create();

        $this->actingAs($user)->postJson('/tutor/lessons/bias-variance', ['mode' => 'ask'])->assertStatus(422);
        $this->actingAs($user)->postJson('/tutor/lessons/bias-variance', ['mode' => 'hint'])->assertStatus(422);

        $this->postJson('/tutor/lessons/bias-variance', ['mode' => 'ask', 'message' => 'Why?'])->assertOk()->assertJsonPath('remaining', 1);
        $this->postJson('/tutor/lessons/bias-variance', ['mode' => 'quiz'])->assertOk()->assertJsonPath('remaining', 0);
        $this->postJson('/tutor/lessons/bias-variance', ['mode' => 'quiz'])->assertStatus(429);
    }

    public function test_guests_cannot_use_the_tutor(): void
    {
        $this->postJson('/tutor/lessons/bias-variance', ['mode' => 'simpler'])->assertUnauthorized();
    }
}
