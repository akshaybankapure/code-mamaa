<?php

namespace App\Services\Learning;

use App\Models\RoleSkillWeight;
use App\Models\Skill;
use Illuminate\Support\Collection;

class RoleSkills
{
    /**
     * Skills that count for a role, with their interview weight, in track then skill order.
     *
     * @return Collection<int, Skill> each with a `weight` attribute
     */
    public static function for(string $role): Collection
    {
        $weights = RoleSkillWeight::where('role', $role)->where('weight', '>', 0)->pluck('weight', 'skill_id');

        return Skill::with('track')
            ->whereIn('id', $weights->keys())
            ->get()
            ->sortBy(fn (Skill $s) => [$s->track->position, $s->position])
            ->values()
            ->each(fn (Skill $s) => $s->setAttribute('weight', (int) $weights[$s->id]));
    }
}
