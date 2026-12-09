<?php

namespace App\Services\Learning;

use App\Models\User;
use Carbon\CarbonImmutable;
use Illuminate\Support\Collection;
use Illuminate\Support\Facades\DB;

/**
 * Daily learning activity for streaks, the heatmap and the daily goal. One activity is one answered
 * question (assessment, practice or lesson check), one coding submission, one mock interview answer or one free library page read.
 */
class ActivityService
{
    public const HEATMAP_WEEKS = 12;

    public function forUser(User $user): array
    {
        $tz = config('learning.activity.timezone', 'UTC');
        $today = CarbonImmutable::now($tz)->startOfDay();
        $since = $today->subDays(365)->utc();

        $counts = $this->timestamps($user, $since)
            ->map(fn ($ts) => CarbonImmutable::parse($ts, 'UTC')->setTimezone($tz)->toDateString())
            ->countBy();

        // Heatmap: whole weeks, Monday first, ending with the current week.
        $start = $today->startOfWeek()->subWeeks(self::HEATMAP_WEEKS - 1);
        $days = [];
        for ($d = $start; $d <= $today; $d = $d->addDay()) {
            $days[] = ['date' => $d->toDateString(), 'count' => (int) ($counts[$d->toDateString()] ?? 0)];
        }

        $goal = (int) config('learning.activity.daily_goal', 5);
        $todayCount = (int) ($counts[$today->toDateString()] ?? 0);

        return [
            'days' => $days,
            'today' => $todayCount,
            'goal' => $goal,
            'streak' => $this->currentStreak($counts, $today),
            'longest' => $this->longestStreak($counts, $today),
            'active_30' => collect(range(0, 29))->filter(fn ($i) => isset($counts[$today->subDays($i)->toDateString()]))->count(),
            'total_12w' => array_sum(array_column($days, 'count')),
        ];
    }

    /** @return Collection<int, string> */
    private function timestamps(User $user, $since): Collection
    {
        $practice = DB::table('practice_attempts')->where('user_id', $user->id)->where('created_at', '>=', $since)->pluck('created_at');
        $assessment = DB::table('assessment_answers')
            ->join('assessments', 'assessments.id', '=', 'assessment_answers.assessment_id')
            ->where('assessments.user_id', $user->id)->where('assessment_answers.created_at', '>=', $since)
            ->pluck('assessment_answers.created_at');
        $dsa = DB::table('dsa_submissions')->where('user_id', $user->id)->where('created_at', '>=', $since)->pluck('created_at');
        $mocks = DB::table('mock_messages')
            ->join('mock_interviews', 'mock_interviews.id', '=', 'mock_messages.mock_interview_id')
            ->where('mock_interviews.user_id', $user->id)->where('mock_messages.role', 'candidate')
            ->where('mock_messages.created_at', '>=', $since)->pluck('mock_messages.created_at');

        $library = DB::table('library_reads')->where('user_id', $user->id)->where('created_at', '>=', $since)->pluck('created_at');

        return $practice->merge($assessment)->merge($dsa)->merge($mocks)->merge($library)->filter();
    }

    /** Consecutive active days ending today, or ending yesterday if today has no activity yet. */
    private function currentStreak(Collection $counts, CarbonImmutable $today): int
    {
        $day = isset($counts[$today->toDateString()]) ? $today : $today->subDay();
        $streak = 0;
        while (isset($counts[$day->toDateString()])) {
            $streak++;
            $day = $day->subDay();
        }

        return $streak;
    }

    private function longestStreak(Collection $counts, CarbonImmutable $today): int
    {
        $best = 0;
        $run = 0;
        for ($d = $today->subDays(365); $d <= $today; $d = $d->addDay()) {
            $run = isset($counts[$d->toDateString()]) ? $run + 1 : 0;
            $best = max($best, $run);
        }

        return $best;
    }
}
