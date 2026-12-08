<?php

namespace App\Http\Controllers;

use App\Models\Lesson;
use App\Models\Question;
use App\Services\Learning\PlanService;
use App\Services\Learning\RoleSkills;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

/** The role roadmap: every skill that matters for the learner's target role, grouped by track and coloured by mastery. */
class RoadmapController extends Controller
{
    public function __invoke(Request $request, PlanService $plan): Response
    {
        $user = $request->user();
        $skills = RoleSkills::for($user->target_role);
        $built = $plan->build($user);

        // Rank each skill by its place in the personal plan (1 = do first).
        $ordered = collect($built['weeks'])->flatMap(fn ($w) => $w['items'])->merge($built['overflow']);
        $rank = $ordered->pluck('skill.id')->values()->flip()->map(fn ($i) => $i + 1);
        $week = collect($built['weeks'])->flatMap(fn ($w) => collect($w['items'])->mapWithKeys(fn ($i) => [$i['skill']['id'] => $w['number']]));
        $items = $ordered->keyBy('skill.id');

        $lessons = Lesson::whereIn('skill_id', $skills->pluck('id'))->get(['skill_id', 'minutes', 'published_at', 'blocks'])->keyBy('skill_id');
        $questions = Question::whereIn('skill_id', $skills->pluck('id'))->selectRaw('skill_id, COUNT(*) as n')->groupBy('skill_id')->pluck('n', 'skill_id');

        $tracks = $skills->groupBy('track_id')->map(function ($group) use ($items, $rank, $week, $lessons, $questions) {
            $track = $group->first()->track;
            $nodes = $group->map(function ($s) use ($items, $rank, $week, $lessons, $questions) {
                $item = $items[$s->id] ?? null;
                $lesson = $lessons[$s->id] ?? null;

                return [
                    'slug' => $s->slug,
                    'name' => $s->name,
                    'summary' => $s->summary,
                    'weight' => $s->weight,
                    'mastery' => $item['mastery'] ?? null,
                    'action' => $item['action'] ?? 'learn',
                    'rank' => $rank[$s->id] ?? null,
                    'week' => $week[$s->id] ?? null,
                    'minutes' => $lesson?->minutes,
                    'has_lesson' => (bool) $lesson?->isPublished(),
                    'questions' => (int) ($questions[$s->id] ?? 0),
                ];
            })->values();
            $known = $nodes->whereNotNull('mastery');

            return [
                'slug' => $track->slug,
                'name' => $track->name,
                'description' => $track->description,
                'position' => $track->position,
                'weight' => round($group->avg('weight'), 1),
                'mastery' => $nodes->count() ? (int) round($nodes->sum(fn ($n) => $n['mastery'] ?? 0) / $nodes->count()) : 0,
                'assessed' => $known->count(),
                'mastered' => $nodes->filter(fn ($n) => ($n['mastery'] ?? 0) >= PlanService::MASTERED)->count(),
                'skills' => $nodes,
            ];
        })->sortBy('position')->values();

        return Inertia::render('Roadmap', [
            'role' => config("learning.roles.{$user->target_role}"),
            'tracks' => $tracks,
            'summary' => [
                'skills' => $skills->count(),
                'mastered' => $tracks->sum('mastered'),
                'assessed' => $tracks->sum('assessed'),
                'weeks' => $built['summary']['weeks_available'],
                'interview_date' => $built['summary']['interview_date'],
            ],
            'next' => collect($built['top'])->map(fn ($i) => ['slug' => $i['skill']['slug'], 'name' => $i['skill']['name'], 'action' => $i['action'], 'track' => $i['track']]),
            'hasAssessment' => (bool) $user->latestCompletedAssessment(),
        ]);
    }
}
