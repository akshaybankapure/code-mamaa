<?php

namespace App\Http\Controllers;

use App\Models\DsaProblem;
use App\Models\DsaSubmission;
use App\Services\Library\LibraryIndex;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

/**
 * DSA coding practice. Code runs in the learner's browser (Web Workers); the server only serves
 * problems and test cases and records the verdicts, so a run costs it one small request.
 */
class DsaController extends Controller
{
    public function index(Request $request, LibraryIndex $library): Response
    {
        $user = $request->user();
        $problems = DsaProblem::published()->orderBy('position')->orderBy('id')
            ->get(['id', 'slug', 'title', 'difficulty', 'pattern', 'topics', 'companies']);

        $solved = $user->dsaSubmissions()->where('status', 'accepted')->distinct()->pluck('dsa_problem_id')->flip();
        $attempted = $user->dsaSubmissions()->distinct()->pluck('dsa_problem_id')->flip();

        $rows = $problems->map(fn ($p) => [
            'slug' => $p->slug,
            'title' => $p->title,
            'difficulty' => $p->difficulty,
            'pattern' => $p->pattern,
            'topics' => $p->topics,
            'companies' => $p->companies ?? [],
            'status' => $solved->has($p->id) ? 'solved' : ($attempted->has($p->id) ? 'attempted' : 'todo'),
        ]);

        $byDifficulty = collect([1, 2, 3])->mapWithKeys(fn ($d) => [$d => [
            'total' => $rows->where('difficulty', $d)->count(),
            'solved' => $rows->where('difficulty', $d)->where('status', 'solved')->count(),
        ]]);

        $recent = $user->dsaSubmissions()->with('problem:id,slug,title')->latest('id')->limit(5)->get()
            ->filter(fn ($s) => $s->problem)
            ->map(fn ($s) => $s->toRow() + ['problem' => ['slug' => $s->problem->slug, 'title' => $s->problem->title]])
            ->values();

        return Inertia::render('Dsa/Index', [
            'problems' => $rows,
            'topics' => config('dsa.topics'),
            'patterns' => config('dsa.patterns'),
            'guides' => collect(config('dsa.patterns'))->keys()
                ->filter(fn ($k) => $library->has("dsa-patterns/{$k}"))
                ->mapWithKeys(fn ($k) => [$k => $library->entries()["dsa-patterns/{$k}"]['url']]),
            'tracks' => config('dsa.tracks'),
            'focus' => ['pattern' => $request->string('pattern')->toString() ?: null, 'track' => $request->string('track')->toString() ?: null],
            'stats' => [
                'solved' => $rows->where('status', 'solved')->count(),
                'total' => $rows->count(),
                'by_difficulty' => $byDifficulty,
                'active_days' => $user->dsaSubmissions()->where('created_at', '>=', now()->subDays(30))
                    ->selectRaw('DATE(created_at) as d')->distinct()->get()->count(),
            ],
            'recent' => $recent,
        ]);
    }

    public function show(Request $request, DsaProblem $problem): Response
    {
        $this->authorizeView($request, $problem);
        $user = $request->user();

        $submissions = $user->dsaSubmissions()->where('dsa_problem_id', $problem->id)->latest('id')->limit(20)->get();
        $solved = $submissions->contains('status', 'accepted')
            || $user->dsaSubmissions()->where('dsa_problem_id', $problem->id)->where('status', 'accepted')->exists();

        // The learner's most recent code per language, so switching devices picks up where they left off.
        $lastCode = $submissions->unique('language')->mapWithKeys(fn ($s) => [$s->language => $s->code]);

        $order = DsaProblem::published()->orderBy('position')->orderBy('id')->pluck('slug')->values();
        $at = $order->search($problem->slug);

        return Inertia::render('Dsa/Show', [
            'problem' => [
                'slug' => $problem->slug,
                'title' => $problem->title,
                'difficulty' => $problem->difficulty,
                'topics' => $problem->topics,
                'pattern' => $problem->pattern,
                'pattern_label' => config("dsa.patterns.{$problem->pattern}.label"),
                'companies' => $problem->companies ?? [],
                'statement' => $problem->statement,
                'constraints' => $problem->constraints ?? [],
                'hints' => $problem->hints ?? [],
                'approach' => $solved ? $problem->approach : null,
                'is_published' => $problem->is_published,
                'starters' => $problem->enabledStarters(),
                'runner' => $problem->runnerConfig(),
                'samples' => $problem->testCases()->where('is_sample', true)->get()->map->toRunner(),
                'hidden_count' => $problem->testCases()->where('is_sample', false)->count(),
            ],
            'languages' => collect(DsaProblem::languages())->map(fn ($l) => ['id' => $l, 'label' => config("dsa.language_labels.$l", $l)]),
            'runnerAssets' => [
                'base' => config('dsa.asset_base_url'),
                'pyodide' => config('dsa.pyodide_index_url'),
                'clang' => config('dsa.clang_bundle_url'),
            ],
            'solved' => $solved,
            'lastCode' => $lastCode,
            'submissions' => $submissions->map->toRow(),
            'prev' => $at !== false && $at > 0 ? $order[$at - 1] : null,
            'next' => $at !== false && $at < $order->count() - 1 ? $order[$at + 1] : null,
        ]);
    }

    /** Every test case, fetched only when the learner submits. */
    public function tests(Request $request, DsaProblem $problem): JsonResponse
    {
        $this->authorizeView($request, $problem);

        return response()->json(['tests' => $problem->testCases->map->toRunner()]);
    }

    public function submit(Request $request, DsaProblem $problem): RedirectResponse
    {
        $this->authorizeView($request, $problem);
        $total = $problem->testCases()->count();

        $data = $request->validate([
            'language' => ['required', Rule::in(DsaProblem::languages())],
            'code' => ['required', 'string', 'max:65000'],
            'status' => ['required', Rule::in(DsaSubmission::STATUSES)],
            'passed' => ['required', 'integer', 'min:0', "max:{$total}"],
            'total' => ['required', 'integer', "in:{$total}"],
            'runtime_ms' => ['nullable', 'integer', 'min:0', 'max:600000'],
        ]);

        // Verdicts come from the browser; keep them at least self-consistent.
        if ($data['status'] === 'accepted' && $data['passed'] !== $total) {
            $data['status'] = 'wrong_answer';
        }

        $request->user()->dsaSubmissions()->create($data + ['dsa_problem_id' => $problem->id]);

        return back();
    }

    private function authorizeView(Request $request, DsaProblem $problem): void
    {
        abort_unless($problem->is_published || $request->user()->isStaff(), 404);
    }
}
