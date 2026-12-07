<?php

namespace App\Http\Controllers;

use App\Models\Question;
use App\Models\Skill;
use App\Services\Learning\MasteryService;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class LessonController extends Controller
{
    public function show(Request $request, Skill $skill, MasteryService $mastery): Response
    {
        $skill->load('track', 'lesson');
        abort_unless($skill->lesson, 404);

        $explain = Question::where('skill_id', $skill->id)->where('type', Question::EXPLAIN);
        $check = ($request->integer('q') ? (clone $explain)->find($request->integer('q')) : null)
            ?? $explain->inRandomOrder()->first();

        return Inertia::render('Lesson', [
            'skill' => ['slug' => $skill->slug, 'name' => $skill->name, 'track' => $skill->track->name, 'summary' => $skill->summary],
            'mastery' => $mastery->forUser($request->user())->get($skill->id),
            'lesson' => $skill->lesson->only(['title', 'intuition', 'key_points', 'interview_angle', 'minutes']),
            'check' => $check?->toPublic(),
        ]);
    }
}
