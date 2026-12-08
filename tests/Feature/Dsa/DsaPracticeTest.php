<?php

namespace Tests\Feature\Dsa;

use App\Models\DsaProblem;
use App\Models\DsaSubmission;
use App\Models\User;
use App\Services\Dsa\StarterCode;
use Database\Seeders\DsaSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class DsaPracticeTest extends TestCase
{
    use RefreshDatabase;

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed(DsaSeeder::class);
    }

    private function learner(): User
    {
        return User::factory()->onboarded()->create();
    }

    public function test_seed_bank_is_complete_and_rerunning_it_keeps_admin_edits(): void
    {
        $this->assertSame(45, DsaProblem::published()->count());
        foreach (DsaProblem::with('testCases')->get() as $p) {
            $this->assertNotEmpty($p->entry, $p->slug);
            $this->assertContains($p->pattern, DsaProblem::patternKeys(), "{$p->slug} pattern");
            $this->assertIsArray($p->companies, $p->slug);
            $this->assertTrue($p->testCases->where('is_sample', true)->isNotEmpty(), "{$p->slug} has no sample test");
            $this->assertTrue($p->testCases->where('is_sample', false)->isNotEmpty(), "{$p->slug} has no hidden test");
            foreach (StarterCode::LANGUAGES as $lang) {
                $this->assertStringContainsString($p->entry, $p->starters[$lang], "{$p->slug} {$lang} starter");
            }
            foreach ($p->testCases as $t) {
                $this->assertCount(count($p->signature['params']), json_decode($t->input, true), "{$p->slug} test {$t->id} arity");
            }
        }

        DsaProblem::where('slug', 'two-sum')->update(['title' => 'Edited']);
        $this->seed(DsaSeeder::class);
        $this->assertSame('Edited', DsaProblem::where('slug', 'two-sum')->value('title'));
        $this->assertSame(45, DsaProblem::count());
    }

    public function test_rerunning_the_seeder_fills_in_patterns_for_problems_that_predate_them(): void
    {
        DsaProblem::where('slug', 'two-sum')->update(['pattern' => null, 'companies' => null, 'position' => 999, 'title' => 'Edited']);
        DsaProblem::where('slug', 'softmax')->update(['pattern' => 'ml-models', 'companies' => ['Acme']]);

        $this->seed(DsaSeeder::class);

        $twoSum = DsaProblem::where('slug', 'two-sum')->first();
        $this->assertSame('arrays-hashing', $twoSum->pattern);
        $this->assertContains('Google', $twoSum->companies);
        $this->assertSame(10, $twoSum->position);
        $this->assertSame('Edited', $twoSum->title);

        // A pattern an admin already set is left alone.
        $softmax = DsaProblem::where('slug', 'softmax')->first();
        $this->assertSame('ml-models', $softmax->pattern);
        $this->assertSame(['Acme'], $softmax->companies);
    }

    public function test_problem_list_groups_by_pattern_and_track(): void
    {
        $this->actingAs($this->learner())->get('/dsa?pattern=ml-llm')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->component('Dsa/Index')
            ->where('focus.pattern', 'ml-llm')
            ->has('patterns.ml-llm', fn (Assert $x) => $x->where('track', 'ml')->etc())
            ->has('tracks', 2)
            ->where('problems.0.pattern', 'arrays-hashing')
            ->where('problems.0.companies', fn ($c) => collect($c)->contains('Google')));

        $this->actingAs($this->learner())->get('/dsa/softmax')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->where('problem.pattern', 'ml-math')
            ->where('problem.pattern_label', 'Math & metrics')
            ->where('problem.starters.python', fn ($code) => str_contains($code, 'def softmax(self, logits: List[float]) -> List[float]:')));
    }

    public function test_problem_list_shows_progress(): void
    {
        $user = $this->learner();
        $twoSum = DsaProblem::where('slug', 'two-sum')->first();
        $stack = DsaProblem::where('slug', 'valid-parentheses')->first();
        $user->dsaSubmissions()->create(['dsa_problem_id' => $twoSum->id, 'language' => 'python', 'code' => 'x', 'status' => 'accepted', 'passed' => 3, 'total' => 3]);
        $user->dsaSubmissions()->create(['dsa_problem_id' => $stack->id, 'language' => 'python', 'code' => 'x', 'status' => 'wrong_answer', 'passed' => 1, 'total' => 3]);

        $this->actingAs($user)->get('/dsa')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->component('Dsa/Index')
            ->has('problems', 45)
            ->where('stats.solved', 1)
            ->where('problems.0.status', 'solved')
            ->where('problems.1.status', 'todo')
            ->where('problems.11.slug', 'valid-parentheses')
            ->where('problems.11.status', 'attempted')
            ->has('recent', 2));
    }

    public function test_problem_page_sends_samples_only_and_locks_the_approach(): void
    {
        $problem = DsaProblem::where('slug', 'two-sum')->first();
        $samples = $problem->testCases()->where('is_sample', true)->count();
        $hidden = $problem->testCases()->where('is_sample', false)->count();

        $this->actingAs($this->learner())->get('/dsa/two-sum')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->component('Dsa/Show')
            ->has('problem.samples', $samples)
            ->where('problem.hidden_count', $hidden)
            ->where('problem.approach', null)
            ->where('problem.runner.entry', 'twoSum')
            ->has('problem.starters', count(DsaProblem::languages()))
            ->where('next', 'contains-duplicate')
            ->where('prev', null));
    }

    public function test_tests_endpoint_returns_every_case(): void
    {
        $problem = DsaProblem::where('slug', 'two-sum')->first();

        $this->actingAs($this->learner())->getJson('/dsa/two-sum/tests')
            ->assertOk()
            ->assertJsonCount($problem->testCases()->count(), 'tests')
            ->assertJsonPath('tests.0.hidden', false);
    }

    public function test_accepted_submission_is_recorded_and_unlocks_the_approach(): void
    {
        $user = $this->learner();
        $problem = DsaProblem::where('slug', 'two-sum')->first();
        $total = $problem->testCases()->count();

        $this->actingAs($user)->from('/dsa/two-sum')->post('/dsa/two-sum/submissions', [
            'language' => 'python', 'code' => 'class Solution: ...', 'status' => 'accepted',
            'passed' => $total, 'total' => $total, 'runtime_ms' => 42,
        ])->assertRedirect('/dsa/two-sum');

        $this->assertDatabaseHas('dsa_submissions', ['user_id' => $user->id, 'dsa_problem_id' => $problem->id, 'status' => 'accepted', 'runtime_ms' => 42]);

        $this->get('/dsa/two-sum')->assertInertia(fn (Assert $p) => $p
            ->where('solved', true)
            ->where('problem.approach', $problem->approach)
            ->where('lastCode.python', 'class Solution: ...')
            ->has('submissions', 1));
    }

    public function test_inconsistent_or_invalid_submissions_are_rejected_or_downgraded(): void
    {
        $user = $this->learner();
        $problem = DsaProblem::where('slug', 'two-sum')->first();
        $total = $problem->testCases()->count();
        $base = ['language' => 'python', 'code' => 'x', 'status' => 'wrong_answer', 'passed' => 0, 'total' => $total];

        $this->actingAs($user);
        $this->post('/dsa/two-sum/submissions', ['total' => $total + 1] + $base)->assertSessionHasErrors('total');
        $this->post('/dsa/two-sum/submissions', ['language' => 'cobol'] + $base)->assertSessionHasErrors('language');
        $this->post('/dsa/two-sum/submissions', ['status' => 'great'] + $base)->assertSessionHasErrors('status');

        $this->post('/dsa/two-sum/submissions', ['status' => 'accepted', 'passed' => $total - 1] + $base)->assertSessionHasNoErrors();
        $this->assertSame('wrong_answer', DsaSubmission::latest('id')->value('status'));
    }

    public function test_drafts_are_hidden_from_learners_but_not_staff(): void
    {
        DsaProblem::where('slug', 'two-sum')->update(['is_published' => false]);

        $this->actingAs($this->learner())->get('/dsa/two-sum')->assertNotFound();
        $this->getJson('/dsa/two-sum/tests')->assertNotFound();
        $this->get('/dsa')->assertInertia(fn (Assert $p) => $p->has('problems', 44));

        $this->actingAs(User::factory()->admin()->onboarded()->create())->get('/dsa/two-sum')->assertOk();
    }

    public function test_practice_needs_an_active_plan(): void
    {
        config(['billing.enforce' => true]);
        $this->actingAs(User::factory()->onboarded()->trialExpired()->create())->get('/dsa')->assertRedirect(route('billing.index'));
    }

    public function test_admin_can_create_and_edit_a_problem(): void
    {
        $admin = User::factory()->admin()->create();
        $this->actingAs($admin);

        $this->get('/admin/dsa')->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Dsa/Index')->has('problems', 45));
        $this->get('/admin/dsa/create')->assertOk();

        $payload = [
            'title' => 'Sum of Two', 'slug' => '', 'difficulty' => 1, 'topics' => ['math'],
            'pattern' => 'ml-math', 'companies' => ' Google, amazon ,google,, Meta ',
            'statement' => 'Add `a` and `b`.', 'constraints' => "a, b fit in int\n", 'hints' => '', 'approach' => 'Just add.',
            'mode' => 'function', 'entry' => 'add', 'compare' => 'json',
            'params' => "a: int\nb: int", 'returns' => 'int', 'regenerate_starters' => true, 'starters' => [],
            'is_published' => true, 'position' => 500,
            'tests' => [
                ['input' => '[1, 2]', 'expected' => '3', 'is_sample' => true],
                ['input' => '[-5, 5]', 'expected' => '0', 'is_sample' => false],
            ],
        ];
        $this->post('/admin/dsa', $payload)->assertRedirect('/admin/dsa/sum-of-two/edit');

        $problem = DsaProblem::where('slug', 'sum-of-two')->firstOrFail();
        $this->assertSame(['a, b fit in int'], $problem->constraints);
        $this->assertSame('ml-math', $problem->pattern);
        $this->assertSame(['Google', 'amazon', 'Meta'], $problem->companies);
        $this->assertStringContainsString('def add(self, a: int, b: int) -> int:', $problem->starters['python']);
        $this->assertStringContainsString('int add(int a, int b)', $problem->starters['cpp']);
        $this->assertSame(2, $problem->testCases()->count());
        $this->assertDatabaseHas('admin_actions', ['action' => 'dsa.problem_created', 'target_id' => $problem->id]);

        $this->get('/admin/dsa/sum-of-two/edit')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->where('problem.params', "a: int\nb: int")->where('problem.companies', 'Google, amazon, Meta')->has('problem.tests', 2));

        $this->put('/admin/dsa/sum-of-two', ['is_published' => false, 'regenerate_starters' => false,
            'starters' => ['python' => 'custom'], 'tests' => [['input' => '[1, 1]', 'expected' => '2', 'is_sample' => true]]] + $payload)
            ->assertRedirect('/admin/dsa/sum-of-two/edit');
        $problem->refresh();
        $this->assertFalse($problem->is_published);
        $this->assertSame(['python' => 'custom'], $problem->starters);
        $this->assertSame(1, $problem->testCases()->count());
    }

    public function test_admin_validation_catches_bad_tests_and_signatures(): void
    {
        $this->actingAs(User::factory()->admin()->create());
        $payload = [
            'title' => 'Bad', 'difficulty' => 1, 'topics' => ['math'], 'statement' => 'x',
            'mode' => 'function', 'entry' => 'f', 'compare' => 'json', 'params' => 'a: integer', 'returns' => 'int',
            'tests' => [['input' => '[1]', 'expected' => '1', 'is_sample' => false]],
        ];
        $this->post('/admin/dsa', $payload)->assertSessionHasErrors(['params', 'tests']);

        $payload['params'] = "a: int\nb: int";
        $payload['tests'] = [['input' => '1, 2', 'expected' => 'three', 'is_sample' => true], ['input' => '[1]', 'expected' => '1', 'is_sample' => true]];
        $this->post('/admin/dsa', $payload)->assertSessionHasErrors(['tests.0.input', 'tests.0.expected', 'tests.1.input']);
        $this->assertSame(45, DsaProblem::count());
    }

    public function test_support_staff_cannot_edit_problems(): void
    {
        $this->actingAs(User::factory()->support()->create())->get('/admin/dsa')->assertForbidden();
    }

    public function test_starter_code_generation(): void
    {
        $s = StarterCode::generate('merge', ['params' => [['intervals', 'int[][]'], ['head', 'ListNode']], 'returns' => 'string[][]']);
        $this->assertStringContainsString('@param {number[][]} intervals', $s['javascript']);
        $this->assertStringContainsString('@param {ListNode} head', $s['javascript']);
        $this->assertStringContainsString('def merge(self, intervals: List[List[int]], head: Optional[ListNode]) -> List[List[str]]:', $s['python']);
        $this->assertStringContainsString('vector<vector<string>> merge(vector<vector<int>>& intervals, ListNode* head)', $s['cpp']);
        $this->assertStringContainsString('public List<List<String>> merge(int[][] intervals, ListNode head)', $s['java']);

        $this->assertFalse(StarterCode::isValidType('void'));
        $this->assertTrue(StarterCode::isValidType('void', true));
        $this->assertFalse(StarterCode::isValidType('int[][][]'));
        $this->assertFalse(StarterCode::isValidType('TreeNode[][]'));
        $this->assertFalse(StarterCode::isValidType('Map'));
    }
}
