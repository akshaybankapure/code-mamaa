<?php

namespace Tests\Feature\Learning;

use App\Models\Assessment;
use App\Models\MockInterview;
use App\Models\Question;
use App\Models\Skill;
use App\Models\User;
use App\Services\Ai\AiClient;
use Database\Seeders\ContentSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use PHPUnit\Framework\Attributes\DataProvider;
use Tests\TestCase;

class LearningLoopTest extends TestCase
{
    use RefreshDatabase;

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed(ContentSeeder::class);
    }

    private function onboardedUser(string $role = 'ml_engineer'): User
    {
        return User::factory()->create([
            'target_role' => $role,
            'seniority' => 'senior',
            'interview_date' => now()->addWeeks(4)->toDateString(),
            'hours_per_week' => 10,
            'onboarded_at' => now(),
        ]);
    }

    public function test_seed_content_is_complete(): void
    {
        $this->assertSame(24, Skill::count());
        foreach (Skill::with('lesson', 'questions')->get() as $skill) {
            $this->assertNotNull($skill->lesson, "{$skill->slug} has no lesson");
            foreach ([1, 2, 3] as $d) {
                $this->assertTrue(
                    $skill->questions->where('type', 'mcq')->where('difficulty', $d)->isNotEmpty(),
                    "{$skill->slug} has no difficulty {$d} MCQ",
                );
            }
            $this->assertTrue($skill->questions->where('type', 'explain')->isNotEmpty(), "{$skill->slug} has no explain question");
            foreach ($skill->questions->where('type', 'mcq') as $q) {
                $this->assertArrayHasKey($q->answer_index, $q->options);
            }
        }
    }

    public function test_new_user_is_sent_to_onboarding(): void
    {
        $user = User::factory()->create();

        $this->actingAs($user)->get('/dashboard')->assertRedirect(route('onboarding.show'));

        $this->actingAs($user)->post('/onboarding', [
            'target_role' => 'data_scientist',
            'seniority' => 'senior',
            'interview_date' => now()->addWeeks(6)->toDateString(),
            'hours_per_week' => 8,
        ])->assertRedirect(route('dashboard'));

        $this->assertTrue($user->fresh()->isOnboarded());
        $this->actingAs($user)->get('/dashboard')->assertOk();
    }

    public function test_onboarding_rejects_unknown_role(): void
    {
        $user = User::factory()->create();

        $this->actingAs($user)->post('/onboarding', [
            'target_role' => 'astronaut',
            'seniority' => 'senior',
            'hours_per_week' => 8,
        ])->assertSessionHasErrors('target_role');
    }

    public function test_adaptive_assessment_runs_to_completion_and_sets_mastery(): void
    {
        $user = $this->onboardedUser();

        $this->actingAs($user)->post('/assessment')->assertRedirect();
        $assessment = Assessment::firstOrFail();
        $this->assertSame(48, $assessment->question_count);

        // Answer everything correctly: each skill should step from medium to hard.
        $served = 0;
        while (true) {
            $response = $this->actingAs($user)->get(route('assessment.show', $assessment));
            if ($response->isRedirect()) {
                break;
            }
            $props = $response->viewData('page')['props'];
            $question = Question::find($props['question']['id']);
            $this->actingAs($user)->post(route('assessment.answer', $assessment), [
                'question_id' => $question->id,
                'selected_index' => $question->answer_index,
            ])->assertSessionHas('feedback.is_correct', true);
            $served++;
            $this->assertLessThan(100, $served, 'assessment did not terminate');
        }

        $this->assertSame(48, $served);
        $this->assertSame('completed', $assessment->fresh()->status);
        $this->assertSame(24, $user->masteries()->count());
        $this->assertSame(95, (int) $user->masteries()->max('mastery'));

        $this->actingAs($user)->get(route('assessment.result', $assessment))->assertOk();
    }

    public function test_wrong_answer_steps_difficulty_down(): void
    {
        $user = $this->onboardedUser();
        $this->actingAs($user)->post('/assessment');
        $assessment = Assessment::firstOrFail();

        $first = $this->actingAs($user)->get(route('assessment.show', $assessment))->viewData('page')['props']['question'];
        $this->assertSame(2, $first['difficulty']);
        $q = Question::find($first['id']);
        $this->actingAs($user)->post(route('assessment.answer', $assessment), [
            'question_id' => $q->id,
            'selected_index' => ($q->answer_index + 1) % count($q->options),
        ]);

        $second = $this->actingAs($user)->get(route('assessment.show', $assessment))->viewData('page')['props']['question'];
        $this->assertSame(1, $second['difficulty']);
        $this->assertSame($q->skill_id, Question::find($second['id'])->skill_id);
    }

    public function test_users_cannot_see_each_others_assessments_or_mocks(): void
    {
        $owner = $this->onboardedUser();
        $other = $this->onboardedUser();
        $this->actingAs($owner)->post('/assessment');
        $this->actingAs($owner)->post('/mocks', ['round_type' => 'ml_concepts']);

        $this->actingAs($other)->get(route('assessment.show', Assessment::first()))->assertForbidden();
        $this->actingAs($other)->get(route('mocks.show', MockInterview::first()))->assertForbidden();
    }

    public function test_plan_ranks_weak_high_weight_skills_first(): void
    {
        $user = $this->onboardedUser();
        foreach (Skill::all() as $skill) {
            $user->masteries()->create(['skill_id' => $skill->id, 'mastery' => 90, 'evidence' => 2]);
        }
        $weak = Skill::where('slug', 'recommendation-systems')->first(); // weight 5 for ML engineer
        $user->masteries()->where('skill_id', $weak->id)->update(['mastery' => 10]);

        $props = $this->actingAs($user)->get('/plan')->assertOk()->viewData('page')['props'];

        $this->assertSame('recommendation-systems', $props['plan']['weeks'][0]['items'][0]['skill']['slug']);
        $this->assertSame('learn', $props['plan']['weeks'][0]['items'][0]['action']);
        $this->assertSame(4, $props['plan']['summary']['weeks_available']);
    }

    public function test_practice_mcq_updates_mastery(): void
    {
        $user = $this->onboardedUser();
        $q = Question::where('type', 'mcq')->firstOrFail();

        // Every difficulty band (mastery picks easy, medium or hard first).
        foreach ([10, 55, 90] as $level) {
            $user->masteries()->updateOrCreate(['skill_id' => $q->skill_id], ['mastery' => $level]);
            $this->actingAs($user)->get(route('practice.show', $q->skill->slug))->assertOk();
        }
        $user->masteries()->delete();
        $this->actingAs($user)->post('/practice', [
            'question_id' => $q->id,
            'source' => 'practice',
            'selected_index' => $q->answer_index,
        ])->assertRedirect(route('practice.show', ['skill' => $q->skill->slug, 'q' => $q->id]));

        $this->assertSame(100, (int) $user->masteries()->where('skill_id', $q->skill_id)->value('mastery'));
    }

    public function test_explain_answer_is_graded_offline_against_rubric(): void
    {
        $user = $this->onboardedUser();
        $q = Question::where('type', 'explain')->whereHas('skill', fn ($s) => $s->where('slug', 'bias-variance'))->firstOrFail();

        $this->actingAs($user)->get(route('lessons.show', 'bias-variance'))->assertOk();
        $this->actingAs($user)->post('/practice', [
            'question_id' => $q->id,
            'source' => 'lesson_check',
            'answer' => 'High bias means the model is too simple and underfits; high variance means it overfits and is sensitive '
                .'to the training sample. Compare training error and validation error: a big gap means variance, so add '
                .'regularization or more data.',
        ])->assertSessionHas('feedback.graded_by', 'offline');

        $this->assertSame(100, $user->practiceAttempts()->first()->score);
    }

    public function test_offline_mock_interview_full_flow_produces_scorecard(): void
    {
        $user = $this->onboardedUser('ai_engineer');

        $this->actingAs($user)->post('/mocks', ['round_type' => 'llm_system_design'])->assertRedirect();
        $mock = MockInterview::firstOrFail();
        $this->assertCount(3, $mock->question_ids);
        $this->assertSame(1, $mock->messages()->count());

        for ($i = 0; $i < 6; $i++) {
            $this->actingAs($user)->post(route('mocks.reply', $mock), [
                'answer' => 'I would chunk and embed documents, use hybrid retrieval with a reranker, cite sources, '
                    .'and evaluate with a golden test set before shipping.',
            ])->assertRedirect(route('mocks.show', $mock));
        }

        $mock->refresh();
        $this->assertSame('completed', $mock->status);
        $this->assertCount(3, $mock->scorecard['items']);
        $this->assertGreaterThan(0, $mock->score);
        $this->actingAs($user)->post(route('mocks.reply', $mock), ['answer' => 'late'])->assertStatus(409);

        $readiness = $this->actingAs($user)->get('/dashboard')->viewData('page')['props']['readiness'];
        $this->assertNotNull($readiness['rounds']['llm_system_design']['score']);
    }

    public function test_mock_round_must_match_role(): void
    {
        $user = $this->onboardedUser('ai_engineer');

        $this->actingAs($user)->post('/mocks', ['round_type' => 'stats_product_case'])->assertSessionHasErrors('round_type');
    }

    public function test_ai_grader_is_used_when_configured(): void
    {
        $this->app->instance(AiClient::class, new class implements AiClient
        {
            public function enabled(): bool
            {
                return true;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                return 'Here you go: {"covered":[1,2],"score":55,"comment":"Good start."}';
            }
        });

        $user = $this->onboardedUser();
        $q = Question::where('type', 'explain')->firstOrFail();

        $this->actingAs($user)->post('/practice', [
            'question_id' => $q->id,
            'source' => 'practice',
            'answer' => 'Some answer text here.',
        ])->assertSessionHas('feedback.graded_by', 'ai')->assertSessionHas('feedback.score', 55);
    }

    public function test_ai_failure_falls_back_to_offline_grader(): void
    {
        $this->app->instance(AiClient::class, new class implements AiClient
        {
            public function enabled(): bool
            {
                return true;
            }

            public function chat(array $messages, ?float $temperature = null, ?int $maxTokens = null): string
            {
                throw new \RuntimeException('provider down');
            }
        });

        $user = $this->onboardedUser();
        $q = Question::where('type', 'explain')->firstOrFail();

        $this->actingAs($user)->post('/practice', [
            'question_id' => $q->id,
            'source' => 'practice',
            'answer' => 'Some answer text here.',
        ])->assertSessionHas('feedback.graded_by', 'offline');
    }

    #[DataProvider('repliesWithoutNumericScore')]
    public function test_ai_reply_without_a_numeric_score_falls_back_to_offline_grader(string $reply): void
    {
        $this->mock(AiClient::class, function ($mock) use ($reply) {
            $mock->shouldReceive('enabled')->andReturn(true);
            $mock->shouldReceive('chat')->once()->andReturn($reply);
        });

        $user = $this->onboardedUser();
        $q = Question::where('type', 'explain')->whereHas('skill', fn ($s) => $s->where('slug', 'bias-variance'))->firstOrFail();

        $this->actingAs($user)->post('/practice', [
            'question_id' => $q->id,
            'source' => 'practice',
            'answer' => 'High bias means the model is too simple and underfits; high variance means it overfits and is sensitive '
                .'to the training sample. Compare training error and validation error: a big gap means variance, so add '
                .'regularization or more data.',
        ])->assertSessionHas('feedback.graded_by', 'offline')->assertSessionHas('feedback.score', 100);

        $this->assertSame(100, (int) $user->masteries()->where('skill_id', $q->skill_id)->value('mastery'));
    }

    public static function repliesWithoutNumericScore(): array
    {
        return [
            'missing' => ['{"covered":[1,2],"comment":"Good start."}'],
            'null' => ['{"covered":[1,2],"score":null,"comment":"Good start."}'],
            'text' => ['{"covered":[1,2],"score":"high","comment":"Good start."}'],
        ];
    }
}
