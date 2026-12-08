<?php

namespace Tests\Feature\Learning;

use App\Models\RoleSkillWeight;
use App\Models\Skill;
use App\Models\User;
use App\Services\Learning\MasteryService;
use Database\Seeders\ContentSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class RoadmapTest extends TestCase
{
    use RefreshDatabase;

    public function test_roadmap_shows_role_skills_by_track_with_mastery_and_plan_order(): void
    {
        $this->seed(ContentSeeder::class);
        $user = User::factory()->onboarded()->create(['target_role' => 'data_scientist']);
        $skill = Skill::where('slug', 'bias-variance')->firstOrFail();
        app(MasteryService::class)->set($user, $skill->id, 90, 3);

        // A skill with weight 0 for the role is left off the roadmap.
        $hidden = Skill::where('slug', 'rag')->firstOrFail();
        RoleSkillWeight::where('skill_id', $hidden->id)->update(['weight' => 0]);

        $expected = RoleSkillWeight::where('role', 'data_scientist')->where('weight', '>', 0)->count();

        $this->actingAs($user)->get('/roadmap')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->component('Roadmap')
            ->where('summary.skills', $expected)
            ->where('summary.mastered', 1)
            ->where('tracks.0.skills.0.slug', 'bias-variance')
            ->where('tracks.0.skills.0.mastery', 90)
            ->where('tracks.0.skills.0.has_lesson', true)
            ->has('next', 3)
            ->where('tracks', fn ($tracks) => collect($tracks)->flatMap(fn ($t) => collect($t['skills'])->pluck('slug'))->doesntContain('rag')));
    }
}
