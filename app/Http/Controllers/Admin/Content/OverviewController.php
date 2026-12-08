<?php

namespace App\Http\Controllers\Admin\Content;

use App\Http\Controllers\Controller;
use App\Models\Question;
use App\Models\Track;
use Inertia\Inertia;
use Inertia\Response;

class OverviewController extends Controller
{
    public function __invoke(): Response
    {
        $tracks = Track::with(['skills' => fn ($q) => $q->withCount([
            'questions as mcq_count' => fn ($q) => $q->where('type', Question::MCQ),
            'questions as explain_count' => fn ($q) => $q->where('type', Question::EXPLAIN),
        ])->with(['lesson:id,skill_id,title,blocks,draft,published_at,updated_at,draft_updated_at,minutes', 'weights'])])
            ->orderBy('position')->get();

        $roles = config('learning.roles');
        $rows = $tracks->map(fn (Track $t) => [
            'id' => $t->id,
            'slug' => $t->slug,
            'name' => $t->name,
            'description' => $t->description,
            'skills' => $t->skills->map(fn ($s) => [
                'id' => $s->id,
                'slug' => $s->slug,
                'name' => $s->name,
                'summary' => $s->summary,
                'mcq' => $s->mcq_count,
                'explain' => $s->explain_count,
                'in_plans' => $s->weights->where('weight', '>', 0)->count() > 0,
                'lesson' => $s->lesson ? [
                    'id' => $s->lesson->id,
                    'title' => $s->lesson->title,
                    'status' => $s->lesson->status(),
                    'blocks' => count($s->lesson->draft['blocks'] ?? $s->lesson->blocks ?? []),
                    'minutes' => $s->lesson->minutes,
                    'edited' => ($s->lesson->draft_updated_at ?? $s->lesson->updated_at)?->toIso8601String(),
                ] : null,
            ])->values(),
        ]);

        $skills = $rows->flatMap(fn ($t) => $t['skills']);

        return Inertia::render('Admin/Content/Index', [
            'tracks' => $rows,
            'roles' => $roles,
            'stats' => [
                'tracks' => $rows->count(),
                'skills' => $skills->count(),
                'published' => $skills->filter(fn ($s) => in_array($s['lesson']['status'] ?? null, ['published', 'changes'], true))->count(),
                'drafts' => $skills->filter(fn ($s) => in_array($s['lesson']['status'] ?? null, ['draft', 'changes'], true))->count(),
                'questions' => $skills->sum(fn ($s) => $s['mcq'] + $s['explain']),
                'thin' => $skills->filter(fn ($s) => $s['mcq'] < config('learning.content.min_mcq', 5))->count(),
            ],
            'minMcq' => (int) config('learning.content.min_mcq', 5),
        ]);
    }
}
