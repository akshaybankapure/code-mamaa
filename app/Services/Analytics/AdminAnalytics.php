<?php

namespace App\Services\Analytics;

use App\Models\LoginEvent;
use App\Models\MockInterview;
use App\Models\Payment;
use App\Models\PracticeAttempt;
use App\Models\Subscription;
use App\Models\User;
use App\Support\Money;
use Illuminate\Support\Carbon;
use Illuminate\Support\Facades\Cache;
use Illuminate\Support\Facades\DB;

/**
 * Business and learning metrics for the admin dashboard. Plain aggregate queries,
 * cached for a few minutes so the dashboard never adds real load on shared hosting.
 */
class AdminAnalytics
{
    public const CACHE_KEY = 'admin_analytics';

    public function summary(bool $fresh = false): array
    {
        if ($fresh) {
            Cache::forget(self::CACHE_KEY);
        }

        return Cache::remember(self::CACHE_KEY, now()->addMinutes(10), fn () => $this->compute());
    }

    private function compute(): array
    {
        $now = now();
        $d7 = $now->copy()->subDays(7);
        $d30 = $now->copy()->subDays(30);

        $paidUserIds = Subscription::active()->distinct()->pluck('user_id');
        $usersTotal = User::count();
        $payingEver = Payment::where('status', 'paid')->distinct()->count('user_id');

        $currency = Payment::where('status', 'paid')->groupBy('currency')
            ->orderByRaw('count(*) desc')->value('currency') ?? config('billing.default_plans.0.currency', 'INR');

        $revenue = fn (?Carbon $since = null) => (int) Payment::where('status', 'paid')->where('currency', $currency)
            ->when($since, fn ($q) => $q->where('paid_at', '>=', $since))->sum('amount');

        // Monthly recurring revenue estimate: each active paid plan spread over its length.
        $mrr = (int) round(Subscription::active()->where('source', 'payment')
            ->join('plans', 'plans.id', '=', 'subscriptions.plan_id')
            ->where('plans.currency', $currency)
            ->get(['plans.price', 'plans.duration_days'])
            ->sum(fn ($r) => $r->price * 30 / max(1, $r->duration_days)));

        return [
            'generated_at' => $now->toDateTimeString(),
            'currency' => $currency,
            'kpis' => [
                'users' => $usersTotal,
                'signups_7d' => User::where('created_at', '>=', $d7)->count(),
                'signups_30d' => User::where('created_at', '>=', $d30)->count(),
                'active_7d' => User::where('last_seen_at', '>=', $d7)->count(),
                'active_30d' => User::where('last_seen_at', '>=', $d30)->count(),
                'on_trial' => User::where('trial_ends_at', '>', $now)->whereNotIn('id', $paidUserIds)->count(),
                'paying' => $paidUserIds->count(),
                'conversion' => $usersTotal ? round($payingEver / $usersTotal * 100, 1) : 0,
                'revenue_30d' => Money::format($revenue($d30), $currency),
                'revenue_total' => Money::format($revenue(), $currency),
                'mrr' => Money::format($mrr, $currency),
                'suspended' => User::whereNotNull('suspended_at')->count(),
                'flagged_logins' => LoginEvent::where('suspicious', true)->whereNull('reviewed_at')->count(),
            ],
            'daily' => $this->daily($d30, $currency),
            'funnel' => [
                ['label' => 'Signed up', 'value' => $usersTotal],
                ['label' => 'Onboarded', 'value' => User::whereNotNull('onboarded_at')->count()],
                ['label' => 'Finished assessment', 'value' => DB::table('assessments')->where('status', 'completed')->distinct()->count('user_id')],
                ['label' => 'Practised', 'value' => PracticeAttempt::distinct()->count('user_id')],
                ['label' => 'Did a mock interview', 'value' => MockInterview::where('status', 'completed')->distinct()->count('user_id')],
                ['label' => 'Paid', 'value' => $payingEver],
            ],
            'roles' => collect(config('learning.roles'))->map(fn ($label, $key) => [
                'label' => $label,
                'value' => User::where('target_role', $key)->count(),
            ])->values(),
            'countries' => User::whereNotNull('country_code')->groupBy('country_code')
                ->selectRaw('country_code as label, count(*) as value')->orderByDesc('value')->limit(8)->get(),
            'learning' => [
                'practice_7d' => PracticeAttempt::where('created_at', '>=', $d7)->count(),
                'mocks_7d' => MockInterview::where('status', 'completed')->where('completed_at', '>=', $d7)->count(),
                'avg_practice_score_30d' => (int) round((float) PracticeAttempt::where('created_at', '>=', $d30)->avg('score')),
                'avg_mock_score_30d' => (int) round((float) MockInterview::where('status', 'completed')->where('completed_at', '>=', $d30)->avg('score')),
            ],
        ];
    }

    /** One row per day for the last 30 days: signups, learners active in practice, revenue. */
    private function daily(Carbon $since, string $currency): array
    {
        $signups = User::where('created_at', '>=', $since)
            ->selectRaw('DATE(created_at) as d, count(*) as n')->groupBy('d')->pluck('n', 'd');
        $learners = PracticeAttempt::where('created_at', '>=', $since)
            ->selectRaw('DATE(created_at) as d, count(distinct user_id) as n')->groupBy('d')->pluck('n', 'd');
        $revenue = Payment::where('status', 'paid')->where('currency', $currency)->where('paid_at', '>=', $since)
            ->selectRaw('DATE(paid_at) as d, sum(amount) as n')->groupBy('d')->pluck('n', 'd');

        $days = [];
        for ($day = $since->copy()->addDay()->startOfDay(); $day->lte(now()); $day->addDay()) {
            $key = $day->toDateString();
            $days[] = [
                'date' => $key,
                'signups' => (int) ($signups[$key] ?? 0),
                'learners' => (int) ($learners[$key] ?? 0),
                'revenue' => round(((int) ($revenue[$key] ?? 0)) / 100, 2),
            ];
        }

        return $days;
    }
}
