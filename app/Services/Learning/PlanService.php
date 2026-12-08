<?php

namespace App\Services\Learning;

use App\Models\User;
use Illuminate\Support\Carbon;

/**
 * Builds the weekly study plan live from current mastery, so it re-plans after every session.
 * Gaps are ranked by interview weight x weakness and packed into the weeks before the interview.
 */
class PlanService
{
    public const MASTERED = 80;

    public function __construct(private MasteryService $mastery) {}

    public function build(User $user): array
    {
        $mastery = $this->mastery->forUser($user);
        $hoursPerSkill = (float) config('learning.hours_per_skill', 3);
        $capacity = max(1, (int) ($user->hours_per_week ?? 6));
        $start = Carbon::today()->startOfWeek();
        $weeks = $this->weeksAvailable($user);

        $items = RoleSkills::for($user->target_role)->map(function ($skill) use ($mastery, $hoursPerSkill) {
            $m = $mastery->get($skill->id);
            $known = $m !== null;
            $m ??= 0;
            $mastered = $m >= self::MASTERED;

            return [
                'skill' => ['id' => $skill->id, 'slug' => $skill->slug, 'name' => $skill->name],
                'track' => $skill->track->name,
                'weight' => $skill->weight,
                'mastery' => $known ? $m : null,
                'priority' => $skill->weight * (100 - $m),
                'action' => $mastered ? 'refresh' : ($m >= 50 ? 'practice' : 'learn'),
                'hours' => $mastered ? 0.5 : round(max(0.5, $hoursPerSkill * (100 - $m) / 100), 1),
            ];
        })->sortByDesc('priority')->values();

        $plan = [];
        $overflow = [];
        $week = 0;
        $used = 0.0;
        foreach ($items as $item) {
            if ($used + $item['hours'] > $capacity && $used > 0) {
                $week++;
                $used = 0.0;
            }
            if ($week >= $weeks) {
                $overflow[] = $item; // does not fit before the interview

                continue;
            }
            $plan[$week][] = $item;
            $used += $item['hours'];
        }

        $totalHours = $items->sum('hours');

        return [
            'weeks' => collect($plan)->map(fn ($weekItems, $i) => [
                'number' => $i + 1,
                'starts_on' => $start->copy()->addWeeks($i)->toDateString(),
                'hours' => round(collect($weekItems)->sum('hours'), 1),
                'items' => $weekItems,
            ])->values()->all(),
            'overflow' => $overflow,
            'summary' => [
                'weeks_available' => $weeks,
                'hours_per_week' => $capacity,
                'total_hours' => round($totalHours, 1),
                'over_capacity' => $totalHours > $weeks * $capacity,
                'interview_date' => $user->interview_date?->toDateString(),
            ],
            'top' => $items->reject(fn ($i) => $i['action'] === 'refresh')->take(3)->values()->all(),
        ];
    }

    private function weeksAvailable(User $user): int
    {
        if (! $user->interview_date) {
            return 6; // ASSUMPTION: default horizon when no interview is booked.
        }

        $days = Carbon::today()->diffInDays($user->interview_date, false);

        return (int) max(1, min(26, ceil($days / 7)));
    }
}
