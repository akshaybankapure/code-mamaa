<?php

namespace App\Services\Learning;

use App\Models\SkillMastery;
use App\Models\User;
use Illuminate\Support\Collection;

class MasteryService
{
    /** How much a single new signal moves the estimate (exponential moving average). */
    private const LEARNING_RATE = 0.35;

    /** @return Collection<int, int> mastery keyed by skill id */
    public function forUser(User $user): Collection
    {
        return $user->masteries()->pluck('mastery', 'skill_id')->map(fn ($m) => (int) $m);
    }

    /** Set mastery outright (used by the diagnostic). */
    public function set(User $user, int $skillId, int $mastery, int $evidence): void
    {
        SkillMastery::updateOrCreate(
            ['user_id' => $user->id, 'skill_id' => $skillId],
            ['mastery' => $this->clamp($mastery), 'evidence' => $evidence, 'last_practiced_at' => now()],
        );
    }

    /** Blend a new 0-100 performance signal into the current estimate. */
    public function record(User $user, int $skillId, int $score): int
    {
        $row = SkillMastery::firstOrNew(['user_id' => $user->id, 'skill_id' => $skillId]);
        $new = $row->exists
            ? (int) round($row->mastery * (1 - self::LEARNING_RATE) + $score * self::LEARNING_RATE)
            : $score;

        $row->fill([
            'mastery' => $this->clamp($new),
            'evidence' => ($row->evidence ?? 0) + 1,
            'last_practiced_at' => now(),
        ])->save();

        return $row->mastery;
    }

    private function clamp(int $v): int
    {
        return max(0, min(100, $v));
    }
}
