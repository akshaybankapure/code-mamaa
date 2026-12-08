<?php

namespace App\Http\Controllers;

use App\Models\DsaProblem;
use App\Models\Lesson;
use App\Models\Question;
use App\Models\Track;
use Illuminate\Support\Facades\Cache;
use Illuminate\Support\Facades\Route;
use Inertia\Inertia;
use Inertia\Response;

/** The public landing page: real curriculum numbers and one question visitors can try. */
class WelcomeController extends Controller
{
    public function __invoke(): Response
    {
        $catalog = Cache::remember('welcome:catalog', 600, function () {
            $tracks = Track::with(['skills' => fn ($q) => $q->orderBy('position')])->orderBy('position')->get();
            $problems = DsaProblem::published()->get(['pattern']);
            $mlPatterns = collect(config('dsa.patterns'))->filter(fn ($p) => ($p['track'] ?? null) === 'ml')->keys();

            return [
                'tracks' => $tracks->map(fn (Track $t) => [
                    'slug' => $t->slug,
                    'name' => $t->name,
                    'description' => $t->description,
                    'skills' => $t->skills->pluck('name')->all(),
                ])->values()->all(),
                'stats' => [
                    'tracks' => $tracks->count(),
                    'skills' => $tracks->sum(fn ($t) => $t->skills->count()),
                    'lessons' => Lesson::whereNotNull('published_at')->count(),
                    'questions' => Question::count(),
                    'problems' => $problems->count(),
                    'ml_problems' => $problems->whereIn('pattern', $mlPatterns)->count(),
                ],
            ];
        });

        // A different scenario question each visit, answer included: it is a taster, not a test.
        $sample = Question::with('skill:id,name')
            ->where('type', Question::MCQ)->where('difficulty', '>=', 2)
            ->inRandomOrder()->first();

        return Inertia::render('Welcome', [
            'canLogin' => Route::has('login'),
            'canRegister' => Route::has('register'),
            'roles' => array_values(config('learning.roles')),
            'sample' => $sample ? [
                'skill' => $sample->skill?->name,
                'prompt' => $sample->prompt,
                'options' => $sample->options,
                'answer' => $sample->answer_index,
                'explanation' => $sample->explanation,
            ] : null,
        ] + $catalog);
    }
}
