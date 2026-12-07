<?php

namespace App\Services\Learning;

use App\Models\User;

/**
 * One readiness number per role: weighted skill mastery blended with recent mock interview scores.
 * Mocks are required to reach "ready", because knowing is not the same as performing.
 */
class ReadinessService
{
    public function __construct(private MasteryService $mastery, private PlanService $plan) {}

    public function forUser(User $user): array
    {
        $mastery = $this->mastery->forUser($user);
        $skills = RoleSkills::for($user->target_role);

        $weighted = fn ($set) => ($w = $set->sum('weight'))
            ? (int) round($set->sum(fn ($s) => $s->weight * $mastery->get($s->id, 0)) / $w)
            : 0;

        $tracks = $skills->groupBy(fn ($s) => $s->track->slug)->map(fn ($set) => [
            'slug' => $set->first()->track->slug,
            'name' => $set->first()->track->name,
            'score' => $weighted($set),
            'weight' => (int) round($set->avg('weight')),
        ])->values();

        $rounds = $this->roundsFor($user->target_role);
        $mockScores = collect($rounds)->mapWithKeys(function ($label, $type) use ($user) {
            $scores = $user->mockInterviews()->where('round_type', $type)->where('status', 'completed')
                ->latest('completed_at')->take(3)->pluck('score');

            return [$type => [
                'label' => $label,
                'score' => $scores->isEmpty() ? null : (int) round($scores->avg()),
                'count' => $scores->count(),
            ]];
        });

        $masteryScore = $weighted($skills);
        $mockScore = (int) round($mockScores->avg(fn ($r) => $r['score'] ?? 0));
        $cfg = config('learning.readiness');
        $overall = (int) round($masteryScore * $cfg['mastery_weight'] + $mockScore * $cfg['mock_weight']);

        return [
            'overall' => $overall,
            'mastery' => $masteryScore,
            'mocks' => $mockScore,
            'ready' => $overall >= $cfg['ready_threshold'],
            'threshold' => $cfg['ready_threshold'],
            'tracks' => $tracks->all(),
            'rounds' => $mockScores->all(),
            'next_actions' => $this->nextActions($user, $mockScores->all()),
        ];
    }

    /** @return array<string, string> round type => label for the role */
    public function roundsFor(string $role): array
    {
        return collect(config('learning.rounds'))
            ->filter(fn ($r) => in_array($role, $r['roles'], true))
            ->map(fn ($r) => $r['label'])
            ->all();
    }

    private function nextActions(User $user, array $rounds): array
    {
        if (! $user->latestCompletedAssessment()) {
            return [[
                'kind' => 'assessment',
                'label' => 'Take the skill assessment',
                'detail' => 'About 25 minutes. It finds what you already know so the plan can skip it.',
                'href' => route('assessment.start'),
            ]];
        }

        $actions = [];
        foreach (array_slice($this->plan->build($user)['top'], 0, 2) as $item) {
            $level = $item['mastery'] === null ? 'not assessed' : "mastery {$item['mastery']}%";
            $actions[] = $item['action'] === 'learn'
                ? ['kind' => 'lesson', 'label' => "Learn: {$item['skill']['name']}", 'detail' => "{$item['track']} · {$level}", 'href' => route('lessons.show', $item['skill']['slug'])]
                : ['kind' => 'practice', 'label' => "Practise: {$item['skill']['name']}", 'detail' => "{$item['track']} · {$level}", 'href' => route('practice.show', $item['skill']['slug'])];
        }

        $weakest = collect($rounds)->sortBy(fn ($r) => $r['score'] ?? -1)->keys()->first();
        if ($weakest) {
            $actions[] = [
                'kind' => 'mock',
                'label' => 'Mock interview: '.$rounds[$weakest]['label'],
                'detail' => $rounds[$weakest]['count'] ? "Recent average {$rounds[$weakest]['score']}%" : 'Not tried yet',
                'href' => route('mocks.index', ['round' => $weakest]),
            ];
        }

        return $actions;
    }
}
