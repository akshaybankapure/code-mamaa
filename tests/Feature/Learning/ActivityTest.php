<?php

namespace Tests\Feature\Learning;

use App\Models\DsaProblem;
use App\Models\Question;
use App\Models\User;
use App\Services\Learning\ActivityService;
use Carbon\CarbonImmutable;
use Database\Seeders\ContentSeeder;
use Database\Seeders\DsaSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Support\Facades\DB;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class ActivityTest extends TestCase
{
    use RefreshDatabase;

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed([ContentSeeder::class, DsaSeeder::class]);
        config(['learning.activity.timezone' => 'Asia/Kolkata', 'learning.activity.daily_goal' => 3]);
        // 10:00 in India.
        $this->travelTo(CarbonImmutable::parse('2026-12-08 04:30:00', 'UTC'));
    }

    private function practice(User $user, string $localTime): void
    {
        $at = CarbonImmutable::parse($localTime, 'Asia/Kolkata')->utc();
        DB::table('practice_attempts')->insert([
            'user_id' => $user->id, 'question_id' => Question::first()->id, 'source' => 'practice',
            'answer' => 'x', 'score' => 50, 'created_at' => $at, 'updated_at' => $at,
        ]);
    }

    public function test_streaks_count_local_days_and_survive_until_today_ends(): void
    {
        $user = User::factory()->onboarded()->create();
        // 23:50 local on Dec 7 is 18:20 UTC: it must count for Dec 7, not Dec 8.
        foreach (['2026-12-05 09:00', '2026-12-06 21:00', '2026-12-07 23:50', '2026-12-07 08:00', '2026-12-01 10:00', '2026-12-02 10:00', '2026-12-03 10:00', '2026-12-04 10:00'] as $t) {
            $this->practice($user, $t);
        }

        $a = app(ActivityService::class)->forUser($user);
        $this->assertSame(0, $a['today']);
        $this->assertSame(7, $a['streak']); // Dec 1-7; today is still open
        $this->assertSame(7, $a['longest']);
        $this->assertSame(2, collect($a['days'])->firstWhere('date', '2026-12-07')['count']);
        $this->assertCount(7 * 11 + 2, $a['days']); // 11 full weeks + Mon, Tue of this week
        $this->assertSame('2026-12-08', end($a['days'])['date']);

        $this->practice($user, '2026-12-08 09:59');
        $this->assertSame(8, app(ActivityService::class)->forUser($user)['streak']);
    }

    public function test_coding_and_mock_answers_count_and_a_gap_breaks_the_streak(): void
    {
        $user = User::factory()->onboarded()->create();
        $problem = DsaProblem::first();
        DB::table('dsa_submissions')->insert([
            'user_id' => $user->id, 'dsa_problem_id' => $problem->id, 'language' => 'python', 'code' => 'x',
            'status' => 'accepted', 'passed' => 1, 'total' => 1, 'created_at' => now(), 'updated_at' => now(),
        ]);
        $this->practice($user, '2026-12-06 10:00');

        $a = app(ActivityService::class)->forUser($user);
        $this->assertSame(1, $a['today']);
        $this->assertSame(1, $a['streak']);
        $this->assertSame(2, $a['active_30']);
    }

    public function test_dashboard_shows_activity_and_an_unsolved_problem_of_the_day(): void
    {
        $user = User::factory()->onboarded()->create();
        $this->practice($user, '2026-12-08 09:00');

        $this->actingAs($user)->get('/dashboard')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->where('activity.today', 1)->where('activity.goal', 3)->where('activity.streak', 1)
            ->has('activity.days', 79)->whereNot('dailyProblem', null));
    }
}
