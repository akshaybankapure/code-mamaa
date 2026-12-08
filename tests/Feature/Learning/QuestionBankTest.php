<?php

namespace Tests\Feature\Learning;

use App\Models\Question;
use App\Models\Skill;
use App\Models\User;
use Database\Seeders\ContentSeeder;
use Database\Seeders\QuestionBankSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class QuestionBankTest extends TestCase
{
    use RefreshDatabase;

    public function test_every_bank_question_is_well_formed_and_targets_a_real_skill(): void
    {
        $this->seed(ContentSeeder::class);
        $slugs = Skill::pluck('slug')->all();
        $seen = [];
        foreach (glob(database_path('seeders/content/questions/*.php')) as $file) {
            foreach (require $file as $slug => $bank) {
                $this->assertContains($slug, $slugs, basename($file));
                $this->assertGreaterThanOrEqual(8, count($bank['mcq']), $slug);
                foreach ($bank['mcq'] as [$difficulty, $prompt, $options, $answer, $explanation]) {
                    $this->assertContains($difficulty, [1, 2, 3]);
                    $this->assertCount(4, $options, $prompt);
                    $this->assertSame(4, count(array_unique($options)), "duplicate options: {$prompt}");
                    $this->assertContains($answer, [0, 1, 2, 3]);
                    $this->assertNotSame('', trim($explanation));
                    $this->assertArrayNotHasKey($prompt, $seen, "duplicate prompt: {$prompt}");
                    $seen[$prompt] = true;
                }
                foreach ($bank['explain'] as [$difficulty, $prompt, $rubric]) {
                    $this->assertContains($difficulty, [1, 2, 3]);
                    $this->assertGreaterThanOrEqual(3, count($rubric));
                    foreach ($rubric as $point) {
                        $this->assertNotEmpty($point['point']);
                        $this->assertNotEmpty($point['keywords']);
                    }
                }
            }
        }
        $this->assertGreaterThanOrEqual(24 * 8, count($seen));
    }

    public function test_bank_loads_once_and_admin_deletions_stick(): void
    {
        $this->seed(ContentSeeder::class);
        $before = Question::count();

        $this->seed(QuestionBankSeeder::class);
        $after = Question::count();
        $this->assertGreaterThanOrEqual($before + 24 * 9, $after);

        Question::latest('id')->first()->delete();
        $this->seed(QuestionBankSeeder::class);
        $this->assertSame($after - 1, Question::count(), 'not re-added, and no duplicates');
    }

    public function test_reloading_seed_content_brings_the_bank_back(): void
    {
        $this->seed(ContentSeeder::class);
        $this->seed(QuestionBankSeeder::class);
        $full = Question::count();

        $this->seed(ContentSeeder::class); // replaces unanswered questions with the starter set
        $this->seed(QuestionBankSeeder::class);
        $this->assertSame($full, Question::count());
    }

    public function test_practice_does_not_repeat_recent_questions(): void
    {
        $this->seed(ContentSeeder::class);
        $this->seed(QuestionBankSeeder::class);
        $user = User::factory()->onboarded()->create();
        $skill = Skill::where('slug', 'bias-variance')->firstOrFail();

        $shown = [];
        for ($i = 0; $i < 8; $i++) {
            $this->actingAs($user)->get(route('practice.show', $skill))->assertInertia(function (Assert $p) use (&$shown) {
                $shown[] = $p->toArray()['props']['question']['id'];
            });
            $question = Question::find(end($shown));
            $user->practiceAttempts()->create(['question_id' => $question->id, 'source' => 'practice', 'answer' => 'x', 'score' => 50]);
        }

        $this->assertCount(8, array_unique($shown));
    }
}
