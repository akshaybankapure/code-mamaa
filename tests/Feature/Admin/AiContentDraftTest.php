<?php

namespace Tests\Feature\Admin;

use App\Console\Commands\DraftLessons;
use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\Question;
use App\Models\Skill;
use App\Models\User;
use App\Services\Ai\AiClient;
use App\Services\Ai\AiRateLimited;
use App\Services\Content\LessonMarkdown;
use Database\Seeders\ContentSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Sleep;
use Inertia\Testing\AssertableInertia as Assert;
use RuntimeException;
use Tests\TestCase;

class AiContentDraftTest extends TestCase
{
    use RefreshDatabase;

    public const LESSON = <<<'MD'
TITLE: Softmax, from logits to probabilities

## Intuition
Softmax turns scores into a probability distribution: $\sigma(z)_i = e^{z_i} / \sum_j e^{z_j}$.

> [!KEY] Shift by the max
> Subtract $\max(z)$ first so nothing overflows.

## How it works
$$
\sigma(z)_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}}
$$

```py
def softmax(z):
    m = max(z)
    e = [math.exp(x - m) for x in z]
    return [x / sum(e) for x in e]
```

:::example Two logits
What is softmax([0, 0])?
---
Both get 0.5.
:::

---

:::quiz
Q: What does adding 5 to every logit do?
- [ ] Doubles the top probability
- [x] Nothing
- [ ] Makes the distribution uniform
Explanation: Softmax is shift-invariant.
:::
MD;

    /** @var array<int, array{system: string, user: string, max: ?int}> */
    public array $sent = [];

    private User $admin;

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed(ContentSeeder::class);
        $this->admin = User::factory()->admin()->create();
        Sleep::fake();
    }

    /** A fake model that answers by kind of request: lesson writing, review, or questions. */
    private function fakeAi(array $reviews = ['{"issues": []}'], ?string $questions = null, bool $enabled = true): void
    {
        $this->app->instance(AiClient::class, new class($this, $reviews, $questions, $enabled) implements AiClient
        {
            public function __construct(private $test, private array $reviews, private ?string $questions, private bool $enabled) {}

            public function enabled(): bool
            {
                return $this->enabled;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                $system = $messages[0]['content'];
                $this->test->sent[] = ['system' => $system, 'user' => $messages[1]['content'] ?? '', 'max' => $maxTokens];

                return match (true) {
                    str_contains($system, 'reviewing a lesson') => count($this->reviews) > 1 ? array_shift($this->reviews) : $this->reviews[0],
                    str_contains($system, 'multiple-choice questions') => $this->questions ?? throw new RuntimeException('no questions'),
                    default => AiContentDraftTest::LESSON,
                };
            }
        });
    }

    private function skill(): Skill
    {
        return Skill::with('lesson')->whereHas('lesson')->orderBy('id')->firstOrFail();
    }

    public function test_markdown_dialect_converts_to_every_block_type_and_back(): void
    {
        $blocks = LessonMarkdown::toBlocks(preg_replace('/^TITLE:.*\n/', '', self::LESSON));
        $this->assertSame(['heading', 'markdown', 'callout', 'heading', 'math', 'code', 'example', 'divider', 'quiz'], array_column($blocks, 'type'));
        $this->assertSame('key', $blocks[2]['variant']);
        $this->assertSame('Shift by the max', $blocks[2]['title']);
        $this->assertSame('python', $blocks[5]['language']);
        $this->assertStringContainsString('\frac{e^{z_i - m}}', $blocks[4]['tex']);
        $this->assertSame('Both get 0.5.', $blocks[6]['solution']);
        $this->assertSame(1, $blocks[8]['answer']);
        $this->assertCount(3, $blocks[8]['options']);
        $this->assertSame('Softmax is shift-invariant.', $blocks[8]['explanation']);

        // Round trip keeps the structure.
        $again = LessonMarkdown::toBlocks(LessonMarkdown::fromBlocks($blocks));
        $this->assertSame(array_column($blocks, 'type'), array_column($again, 'type'));
        $this->assertSame($blocks[8]['options'], $again[8]['options']);
    }

    public function test_ai_draft_returns_clean_blocks_and_never_publishes(): void
    {
        $this->fakeAi();
        $skill = $this->skill();
        $lesson = $skill->lesson;
        $before = $lesson->blocks;

        $this->actingAs($this->admin)
            ->postJson(route('admin.content.lessons.ai-draft', $lesson), ['guidance' => 'Aim at senior candidates.'])
            ->assertOk()
            ->assertJsonPath('title', 'Softmax, from logits to probabilities')
            ->assertJsonCount(9, 'blocks')
            ->assertJsonPath('blocks.5.type', 'code');

        $lesson->refresh();
        $this->assertSame($before, $lesson->blocks, 'published content is untouched');
        $this->assertNull($lesson->draft, 'the editor saves the draft, not this endpoint');
        $this->assertStringContainsString($skill->name, $this->sent[0]['user']);
        $this->assertStringContainsString('Aim at senior candidates.', $this->sent[0]['user']);
        $this->assertStringContainsString('CURRENT LESSON', $this->sent[0]['user']);
        $this->assertSame(4000, $this->sent[0]['max']);
        $this->assertTrue(AdminAction::where('action', 'content.lesson_ai_drafted')->exists());
    }

    public function test_review_returns_issues_and_autosave_keeps_them_until_cleared(): void
    {
        $this->fakeAi(['Here you go: {"issues": [{"quote": "Both get 0.5", "problem": "Fine, but say why.", "fix": "Add: equal logits."}, {"problem": ""}]}']);
        $lesson = $this->skill()->lesson;
        $blocks = LessonMarkdown::toBlocks('## A'."\n\nText");

        $issues = $this->actingAs($this->admin)
            ->postJson(route('admin.content.lessons.ai-review', $lesson), ['title' => 'T', 'blocks' => $blocks])
            ->assertOk()->json('issues');
        $this->assertCount(1, $issues);

        $draft = ['title' => 'T', 'minutes' => 3, 'blocks' => $blocks];
        $this->putJson(route('admin.content.lessons.draft', $lesson), $draft + ['source' => 'ai', 'review_notes' => $issues])->assertOk();
        $this->putJson(route('admin.content.lessons.draft', $lesson), $draft)->assertOk(); // an autosave without the fields
        $this->assertSame('ai', $lesson->fresh()->draft['source']);
        $this->assertCount(1, $lesson->fresh()->draft['review_notes']);

        $this->get(route('admin.content.lessons.edit', $lesson))->assertInertia(fn (Assert $p) => $p
            ->where('working.source', 'ai')->has('working.review_notes', 1));

        $this->putJson(route('admin.content.lessons.draft', $lesson), $draft + ['source' => null, 'review_notes' => []])->assertOk();
        $this->assertArrayNotHasKey('source', $lesson->fresh()->draft);
        $this->assertArrayNotHasKey('review_notes', $lesson->fresh()->draft);
    }

    public function test_question_suggestions_are_validated_and_not_saved(): void
    {
        $this->fakeAi(questions: json_encode(['questions' => [
            ['difficulty' => 3, 'prompt' => 'Why subtract the max?', 'options' => ['Speed', 'Overflow', 'Accuracy', 'Style'], 'answer_index' => 1, 'explanation' => 'exp overflows.'],
            ['difficulty' => 2, 'prompt' => 'Broken', 'options' => ['Only one'], 'answer_index' => 0],
            ['difficulty' => 9, 'prompt' => 'Out of range answer', 'options' => ['a', 'b'], 'answer_index' => 5],
        ]]));
        $skill = $this->skill();
        $count = Question::count();

        $this->actingAs($this->admin)
            ->postJson(route('admin.content.skills.ai-questions', $skill), ['count' => 3])
            ->assertOk()
            ->assertJsonCount(1, 'questions')
            ->assertJsonPath('questions.0.answer_index', 1)
            ->assertJsonPath('questions.0.difficulty', 3);

        $this->assertSame($count, Question::count());
        $existing = Question::where('skill_id', $skill->id)->value('prompt');
        $this->assertStringContainsString(mb_substr($existing, 0, 40), $this->sent[0]['user']);
    }

    public function test_ai_endpoints_need_a_model_a_daily_allowance_and_an_admin(): void
    {
        $lesson = $this->skill()->lesson;

        $this->fakeAi(enabled: false);
        $this->actingAs($this->admin)->postJson(route('admin.content.lessons.ai-draft', $lesson))->assertStatus(503);

        $this->fakeAi();
        config(['ai.content.daily_limit' => 1]);
        $this->postJson(route('admin.content.lessons.ai-draft', $lesson))->assertOk();
        $this->postJson(route('admin.content.lessons.ai-draft', $lesson))->assertStatus(429);

        $this->actingAs(User::factory()->onboarded()->create())->postJson(route('admin.content.lessons.ai-draft', $lesson))->assertForbidden();
    }

    public function test_a_rate_limit_gets_a_friendly_message_and_does_not_use_up_the_allowance(): void
    {
        $this->app->instance(AiClient::class, new class implements AiClient
        {
            public function enabled(): bool
            {
                return true;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                throw new AiRateLimited(25);
            }
        });
        config(['ai.content.daily_limit' => 1]);
        $lesson = $this->skill()->lesson;

        $message = $this->actingAs($this->admin)->postJson(route('admin.content.lessons.ai-draft', $lesson))->assertStatus(429)->json('message');
        $this->assertStringContainsString('25 seconds', $message);
        $this->fakeAi();
        $this->postJson(route('admin.content.lessons.ai-draft', $lesson))->assertOk();
    }

    public function test_command_waits_out_rate_limits_and_can_be_resumed(): void
    {
        $this->app->instance(AiClient::class, new class implements AiClient
        {
            public int $calls = 0;

            public function enabled(): bool
            {
                return true;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                if (++$this->calls === 1) {
                    throw new AiRateLimited(45);
                }

                return str_contains($messages[0]['content'], 'reviewing a lesson') ? '{"issues": []}' : AiContentDraftTest::LESSON;
            }
        });
        [$a, $b] = Skill::with('lesson')->whereHas('lesson')->orderBy('id')->take(2)->get();

        $this->artisan('content:draft-lessons', ['--skill' => [$a->slug, $b->slug], '--pause' => 15])->assertSuccessful();

        Sleep::assertSlept(fn ($d) => (int) $d->totalSeconds === 45, 1); // waited out the 429 (longer than the 10 s first backoff)
        Sleep::assertSlept(fn ($d) => (int) $d->totalSeconds === 15, 1); // paused between lessons
        $this->assertSame('ai', $a->lesson->fresh()->draft['source']);
        $this->assertSame('ai', $b->lesson->fresh()->draft['source']);

        // Re-running skips lessons that already have a draft.
        $this->artisan('content:draft-lessons', ['--skill' => [$a->slug, $b->slug]])
            ->expectsOutputToContain('Nothing to draft')->assertSuccessful();
    }

    public function test_command_drafts_short_lessons_with_review_and_revision_without_publishing(): void
    {
        // First review finds a problem, the second (after revising) passes.
        $this->fakeAi(['{"issues": [{"quote": "x", "problem": "Wrong claim.", "fix": "Correct it."}]}', '{"issues": []}']);
        [$short, $busy] = Skill::with('lesson')->whereHas('lesson')->orderBy('id')->take(2)->get();
        $busy->lesson->forceFill(['draft' => ['title' => 'Mine', 'minutes' => 1, 'blocks' => []]])->save();
        $published = $short->lesson->blocks;

        $this->artisan('content:draft-lessons', ['--skill' => [$short->slug, $busy->slug], '--dry-run' => true])->assertSuccessful();
        $this->assertSame([], $this->sent);

        $this->artisan('content:draft-lessons', ['--skill' => [$short->slug, $busy->slug]])->assertSuccessful();

        $lesson = $short->lesson->fresh();
        $this->assertSame($published, $lesson->blocks, 'nothing is published');
        $this->assertSame('ai', $lesson->draft['source']);
        $this->assertSame('Softmax, from logits to probabilities', $lesson->draft['title']);
        $this->assertArrayNotHasKey('review_notes', $lesson->draft);
        $this->assertSame('changes', $lesson->status());
        $this->assertSame('Mine', $busy->lesson->fresh()->draft['title'], 'a draft in progress is left alone');
        // draft, review, revise, review
        $this->assertCount(4, $this->sent);
        $this->assertStringContainsString('Wrong claim.', $this->sent[2]['user']);
    }

    public function test_publish_clean_publishes_passing_drafts_and_leaves_flagged_ones(): void
    {
        // Lesson one passes review; lesson two is flagged on both reviews.
        $issue = '{"issues": [{"quote": "x", "problem": "Wrong claim.", "fix": "Correct it."}]}';
        $this->fakeAi(['{"issues": []}', $issue, $issue]);
        [$clean, $flagged] = Skill::with('lesson')->whereHas('lesson')->orderBy('id')->take(2)->get();
        $clean->lesson->forceFill(['blocks' => [['id' => 'a1', 'type' => 'markdown', 'text' => 'Too short.']]])->save();
        $flaggedBlocks = $flagged->lesson->blocks;

        $this->artisan('content:draft-lessons', ['--skill' => [$clean->slug, $flagged->slug], '--publish-clean' => true, '--max-tokens' => 3000])
            ->expectsOutputToContain('Drafted 2, published 1, left 1 for review')
            ->assertSuccessful();

        $live = $clean->lesson->fresh();
        $this->assertNull($live->draft);
        $this->assertSame('Softmax, from logits to probabilities', $live->title);
        $this->assertSame('published', $live->status());
        $this->assertDatabaseHas('lesson_revisions', ['lesson_id' => $live->id, 'user_id' => null]);
        $this->assertDatabaseHas('admin_actions', ['action' => 'content.lesson_published', 'target_id' => $live->id]);
        $this->assertSame(3000, $this->sent[0]['max']);

        $held = $flagged->lesson->fresh();
        $this->assertSame($flaggedBlocks, $held->blocks, 'flagged draft is not published');
        $this->assertCount(1, $held->draft['review_notes']);
    }

    public function test_command_stops_cleanly_when_the_daily_quota_is_spent(): void
    {
        $this->app->instance(AiClient::class, new class implements AiClient
        {
            public int $calls = 0;

            public function enabled(): bool
            {
                return true;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                $this->calls++;
                throw new AiRateLimited(1800, 'Rate limit reached on tokens per day (TPD)');
            }
        });
        $slugs = Skill::whereHas('lesson')->orderBy('id')->take(3)->pluck('slug')->all();

        $this->artisan('content:draft-lessons', ['--skill' => $slugs])
            ->expectsOutputToContain('quota is spent')
            ->assertExitCode(DraftLessons::QUOTA_SPENT);

        $this->assertSame(1, app(AiClient::class)->calls, 'no retries or further lessons once the day is spent');
    }

    public function test_command_can_run_on_its_own_model_picked_from_what_the_provider_offers(): void
    {
        config(['ai.base_url' => 'https://api.example.test/v1', 'ai.api_key' => 'k', 'ai.model' => 'live/model', 'ai.stream' => true, 'ai.reasoning_effort' => 'default']);
        $this->app->forgetInstance(AiClient::class);
        Http::fake([
            'api.example.test/v1/models' => ['data' => [['id' => 'live/model'], ['id' => 'second/choice']]],
            'api.example.test/v1/chat/completions' => fn ($r) => Http::response(['choices' => [['message' => [
                'content' => str_contains($r['messages'][0]['content'], 'reviewing a lesson') ? '{"issues": []}' : self::LESSON,
            ]]]]),
        ]);
        $skill = $this->skill();

        $this->artisan('content:draft-lessons', ['--skill' => [$skill->slug], '--model' => 'gone/model, second/choice', '--reasoning-effort' => 'low'])
            ->expectsOutputToContain('Model: second/choice')->assertSuccessful();

        Http::assertSent(fn ($r) => str_ends_with($r->url(), '/chat/completions')
            && $r['model'] === 'second/choice' && $r['stream'] === false && $r['reasoning_effort'] === 'low');
        Http::assertNotSent(fn ($r) => ($r['model'] ?? null) === 'live/model');
    }

    public function test_an_unreadable_review_keeps_the_draft_unpublished_with_a_note(): void
    {
        $this->fakeAi(['not json at all']);
        $skill = $this->skill();
        $skill->lesson->forceFill(['blocks' => [['id' => 'a1', 'type' => 'markdown', 'text' => 'Too short.']]])->save();

        $this->artisan('content:draft-lessons', ['--skill' => [$skill->slug], '--publish-clean' => true])
            ->expectsOutputToContain('Drafted 1, published 0, left 1 for review')
            ->assertSuccessful();

        $lesson = $skill->lesson->fresh();
        $this->assertSame('ai', $lesson->draft['source']);
        $this->assertStringContainsString('could not be completed', $lesson->draft['review_notes'][0]['problem']);
        $this->assertCount(2, $this->sent, 'draft and one review; no revision of an unreadable review');
    }

    public function test_daily_token_share_stops_the_job_and_counts_across_runs(): void
    {
        config(['ai.base_url' => 'https://api.example.test/v1', 'ai.api_key' => 'k', 'ai.model' => 'live/model', 'ai.stream' => false]);
        $this->app->forgetInstance(AiClient::class);
        Http::fake([
            'api.example.test/v1/chat/completions' => fn ($r) => Http::response(['usage' => ['total_tokens' => 20000], 'choices' => [['message' => [
                'content' => str_contains($r['messages'][0]['content'], 'reviewing a lesson') ? '{"issues": []}' : self::LESSON,
            ]]]]),
        ]);
        $slugs = Skill::whereHas('lesson')->orderBy('id')->take(4)->pluck('slug')->all();

        // 40k per lesson (draft + review): a lesson starts only while 25k more fits, so two run.
        $this->artisan('content:draft-lessons', ['--skill' => $slugs, '--model' => 'bulk/model', '--daily-tokens' => 70000])
            ->expectsOutputToContain('used 80000 of its 70000 tokens')
            ->assertExitCode(DraftLessons::QUOTA_SPENT);
        $this->assertSame(2, Lesson::whereNotNull('draft')->count());

        // A later run inside the same 24 hours starts with the spend already counted.
        $this->artisan('content:draft-lessons', ['--skill' => $slugs, '--model' => 'bulk/model', '--daily-tokens' => 70000])
            ->assertExitCode(DraftLessons::QUOTA_SPENT);
        $this->assertSame(2, Lesson::whereNotNull('draft')->count());

        $this->travel(25)->hours();
        $this->artisan('content:draft-lessons', ['--skill' => $slugs, '--model' => 'bulk/model', '--daily-tokens' => 70000])
            ->assertSuccessful();
        $this->assertSame(4, Lesson::whereNotNull('draft')->count());
    }

    public function test_minor_notes_alone_do_not_block_publishing(): void
    {
        $this->fakeAi(['{"issues": [{"severity": "minor", "quote": "x", "problem": "Could mention temperature.", "fix": "Add a line."}]}']);
        $skill = $this->skill();
        $skill->lesson->forceFill(['blocks' => [['id' => 'a1', 'type' => 'markdown', 'text' => 'Too short.']]])->save();

        $this->artisan('content:draft-lessons', ['--skill' => [$skill->slug], '--publish-clean' => true])
            ->expectsOutputToContain('published 1')
            ->assertSuccessful();

        $this->assertNull($skill->lesson->fresh()->draft);
        $this->assertCount(2, $this->sent, 'no revision for minor notes');
        $log = AdminAction::where('action', 'content.lesson_published')->latest('id')->first();
        $this->assertSame('Could mention temperature.', $log->meta['minor_notes'][0]['problem']);
    }

    public function test_overview_flags_short_lessons_and_ai_drafts(): void
    {
        $lesson = $this->skill()->lesson;
        $lesson->forceFill(['draft' => ['title' => 'x', 'minutes' => 1, 'blocks' => [], 'source' => 'ai']])->save();

        $this->actingAs($this->admin)->get(route('admin.content.index'))->assertInertia(fn (Assert $p) => $p
            ->where('stats.ai_drafts', 1)
            ->where('minWords', 500)
            ->has('stats.short')
            ->has('tracks.0.skills.0.lesson.words'));
    }
}
