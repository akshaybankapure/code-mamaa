<?php

namespace App\Http\Controllers;

use App\Models\Question;
use App\Models\Skill;
use App\Services\Learning\MasteryService;
use App\Services\Library\LibraryIndex;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class LessonController extends Controller
{
    public function show(Request $request, Skill $skill, MasteryService $mastery, LibraryIndex $library): Response
    {
        $skill->load('track.skills', 'lesson');
        abort_unless($skill->lesson, 404);
        $lesson = $skill->lesson;

        $explain = Question::where('skill_id', $skill->id)->where('type', Question::EXPLAIN);
        $check = ($request->integer('q') ? (clone $explain)->find($request->integer('q')) : null)
            ?? $explain->inRandomOrder()->first();

        $levels = $mastery->forUser($request->user());
        $siblings = $skill->track->skills->values();
        $i = $siblings->search(fn ($s) => $s->id === $skill->id);
        $link = fn (?Skill $s) => $s ? ['slug' => $s->slug, 'name' => $s->name] : null;

        return Inertia::render('Lesson', [
            'skill' => ['slug' => $skill->slug, 'name' => $skill->name, 'track' => $skill->track->name, 'summary' => $skill->summary],
            'mastery' => $levels->get($skill->id),
            'lesson' => [
                'title' => $lesson->title,
                'minutes' => $lesson->minutes,
                'blocks' => $lesson->isPublished() ? $lesson->blocks : [],
                'published' => $lesson->isPublished(),
                'updated' => $lesson->published_at?->toDateString(),
            ],
            'track' => [
                'name' => $skill->track->name,
                'skills' => $siblings->map(fn ($s) => [
                    'slug' => $s->slug,
                    'name' => $s->name,
                    'mastery' => $levels->get($s->id),
                    'current' => $s->id === $skill->id,
                ]),
            ],
            'prev' => $link($i > 0 ? $siblings[$i - 1] : null),
            'next' => $link($siblings[$i + 1] ?? null),
            'check' => $check?->toPublic(),
            'reading' => $library->relatedTo($skill->track->slug, $skill->name.' '.$skill->slug.' '.$lesson->title)
                ->map(fn ($e) => ['title' => $e['title'], 'url' => $e['url']]),
            'canEdit' => $request->user()->isAdmin() ? $lesson->id : null,
        ]);
    }
}
