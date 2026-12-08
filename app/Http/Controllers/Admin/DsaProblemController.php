<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\DsaProblem;
use App\Services\Dsa\StarterCode;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Str;
use Illuminate\Validation\Rule;
use Illuminate\Validation\Validator;
use Inertia\Inertia;
use Inertia\Response;

class DsaProblemController extends Controller
{
    public function index(): Response
    {
        $problems = DsaProblem::withCount([
            'testCases',
            'testCases as sample_count' => fn ($q) => $q->where('is_sample', true),
            'submissions',
            'submissions as accepted_count' => fn ($q) => $q->where('status', 'accepted'),
        ])->orderBy('position')->orderBy('id')->get();

        $solvers = DB::table('dsa_submissions')->where('status', 'accepted')
            ->selectRaw('dsa_problem_id, COUNT(DISTINCT user_id) as n')->groupBy('dsa_problem_id')->pluck('n', 'dsa_problem_id');

        return Inertia::render('Admin/Dsa/Index', [
            'problems' => $problems->map(fn ($p) => [
                'id' => $p->id,
                'slug' => $p->slug,
                'title' => $p->title,
                'difficulty' => $p->difficulty,
                'pattern' => $p->pattern,
                'topics' => $p->topics,
                'is_published' => $p->is_published,
                'tests' => $p->test_cases_count,
                'samples' => $p->sample_count,
                'submissions' => $p->submissions_count,
                'acceptance' => $p->submissions_count ? (int) round(100 * $p->accepted_count / $p->submissions_count) : null,
                'solvers' => (int) ($solvers[$p->id] ?? 0),
                'updated' => $p->updated_at?->toDateString(),
            ]),
            'topics' => config('dsa.topics'),
            'patterns' => config('dsa.patterns'),
        ]);
    }

    public function create(): Response
    {
        return $this->form(null);
    }

    public function edit(DsaProblem $problem): Response
    {
        return $this->form($problem);
    }

    public function store(Request $request): RedirectResponse
    {
        $problem = DB::transaction(fn () => $this->save($request, new DsaProblem));
        AdminAction::record('dsa.problem_created', $problem, ['slug' => $problem->slug]);

        return redirect()->route('admin.dsa.edit', $problem)->with('status', "Problem \"{$problem->title}\" created.");
    }

    public function update(Request $request, DsaProblem $problem): RedirectResponse
    {
        DB::transaction(fn () => $this->save($request, $problem));
        AdminAction::record('dsa.problem_updated', $problem, ['slug' => $problem->slug, 'published' => $problem->is_published]);

        return redirect()->route('admin.dsa.edit', $problem)->with('status', "Problem \"{$problem->title}\" saved.");
    }

    private function form(?DsaProblem $problem): Response
    {
        $sig = $problem?->signature;

        return Inertia::render('Admin/Dsa/Edit', [
            'problem' => $problem ? [
                'id' => $problem->id,
                'slug' => $problem->slug,
                'title' => $problem->title,
                'difficulty' => $problem->difficulty,
                'pattern' => $problem->pattern ?? '',
                'topics' => $problem->topics,
                'companies' => implode(', ', $problem->companies ?? []),
                'statement' => $problem->statement,
                'constraints' => implode("\n", $problem->constraints ?? []),
                'hints' => implode("\n", $problem->hints ?? []),
                'approach' => $problem->approach ?? '',
                'mode' => $problem->mode,
                'entry' => $problem->entry ?? '',
                'compare' => $problem->compare,
                'params' => collect($sig['params'] ?? [])->map(fn ($p) => "{$p[0]}: {$p[1]}")->implode("\n"),
                'returns' => $sig['returns'] ?? '',
                'starters' => $problem->starters,
                'is_published' => $problem->is_published,
                'position' => $problem->position,
                'tests' => $problem->testCases->map(fn ($t) => [
                    'input' => $t->input, 'expected' => $t->expected, 'is_sample' => $t->is_sample,
                ]),
            ] : null,
            'topics' => config('dsa.topics'),
            'patterns' => config('dsa.patterns'),
            'languages' => StarterCode::LANGUAGES,
            'languageLabels' => config('dsa.language_labels'),
        ]);
    }

    private function save(Request $request, DsaProblem $problem): DsaProblem
    {
        $request->merge(['slug' => Str::slug($request->input('slug') ?: $request->input('title', ''))]);

        $data = $request->validate([
            'title' => ['required', 'string', 'max:255'],
            'slug' => ['required', 'string', 'max:96', Rule::unique('dsa_problems', 'slug')->ignore($problem->id)],
            'difficulty' => ['required', 'integer', 'in:1,2,3'],
            'topics' => ['required', 'array', 'min:1'],
            'topics.*' => [Rule::in(array_keys(config('dsa.topics')))],
            'pattern' => ['nullable', Rule::in(DsaProblem::patternKeys())],
            'companies' => ['nullable', 'string', 'max:500'],
            'statement' => ['required', 'string', 'max:20000'],
            'constraints' => ['nullable', 'string', 'max:5000'],
            'hints' => ['nullable', 'string', 'max:5000'],
            'approach' => ['nullable', 'string', 'max:20000'],
            'mode' => ['required', Rule::in(DsaProblem::MODES)],
            'entry' => ['nullable', 'required_if:mode,function', 'regex:/^[A-Za-z_]\w*$/', 'max:64'],
            'compare' => ['required', Rule::in(DsaProblem::COMPARES)],
            'params' => ['nullable', 'string', 'max:2000'],
            'returns' => ['nullable', 'string', 'max:32'],
            'regenerate_starters' => ['boolean'],
            'starters' => ['nullable', 'array'],
            'starters.*' => ['nullable', 'string', 'max:20000'],
            'is_published' => ['boolean'],
            'position' => ['nullable', 'integer', 'min:0', 'max:65000'],
            'tests' => ['required', 'array', 'min:1', 'max:200'],
            'tests.*.input' => ['present', 'nullable', 'string', 'max:100000'],
            'tests.*.expected' => ['required', 'string', 'max:100000'],
            'tests.*.is_sample' => ['boolean'],
        ], [], ['tests.*.input' => 'test input', 'tests.*.expected' => 'expected output']);

        $signature = null;
        validator($data)->after(function (Validator $v) use ($data, &$signature) {
            if ($data['mode'] === 'function') {
                $signature = $this->parseSignature($data['params'] ?? '', $data['returns'] ?? '', $v);
                foreach ($data['tests'] as $i => $t) {
                    $args = json_decode($t['input'] ?? '', true);
                    if (! is_array($args) || ! array_is_list($args)) {
                        $v->errors()->add("tests.$i.input", 'Test '.($i + 1).': input must be a JSON array of arguments, e.g. [[2,7,11,15], 9].');
                    } elseif ($signature && count($args) !== count($signature['params'])) {
                        $v->errors()->add("tests.$i.input", 'Test '.($i + 1).': expected '.count($signature['params']).' arguments, got '.count($args).'.');
                    }
                    if (json_decode($t['expected']) === null && trim($t['expected']) !== 'null') {
                        $v->errors()->add("tests.$i.expected", 'Test '.($i + 1).': expected output must be JSON.');
                    }
                }
            }
            if (! collect($data['tests'])->contains(fn ($t) => ! empty($t['is_sample']))) {
                $v->errors()->add('tests', 'Mark at least one test as a sample, so learners can run their code before submitting.');
            }
        })->validate();

        $starters = array_filter($data['starters'] ?? [], fn ($c) => trim((string) $c) !== '');
        if ($signature && ($request->boolean('regenerate_starters') || ! $starters)) {
            $starters = StarterCode::generate($data['entry'], $signature);
        }

        $problem->fill([
            'title' => $data['title'],
            'slug' => $data['slug'],
            'difficulty' => $data['difficulty'],
            'topics' => array_values($data['topics']),
            'pattern' => $data['pattern'] ?? null,
            'companies' => $this->companies($data['companies'] ?? ''),
            'statement' => $data['statement'],
            'constraints' => $this->lines($data['constraints'] ?? ''),
            'hints' => $this->lines($data['hints'] ?? ''),
            'approach' => $data['approach'] ?: null,
            'mode' => $data['mode'],
            'entry' => $data['mode'] === 'function' ? $data['entry'] : null,
            'compare' => $data['compare'],
            'signature' => $signature,
            'starters' => (object) $starters,
            'is_published' => $request->boolean('is_published'),
            'position' => $data['position'] ?? $problem->position ?? 0,
        ])->save();

        $problem->testCases()->delete();
        foreach (array_values($data['tests']) as $i => $t) {
            $problem->testCases()->create([
                'input' => (string) ($t['input'] ?? ''),
                'expected' => $t['expected'],
                'is_sample' => ! empty($t['is_sample']),
                'position' => $i,
            ]);
        }

        return $problem;
    }

    private function parseSignature(string $params, string $returns, Validator $v): ?array
    {
        $out = [];
        foreach ($this->lines($params) as $line) {
            if (! preg_match('/^([A-Za-z_]\w*)\s*:\s*(\S+)$/', $line, $m) || ! StarterCode::isValidType($m[2])) {
                $v->errors()->add('params', "Can't read parameter \"{$line}\". Use one per line, like \"nums: int[]\".");

                return null;
            }
            $out[] = [$m[1], $m[2]];
        }
        $returns = trim($returns) ?: 'void';
        if (! StarterCode::isValidType($returns, true)) {
            $v->errors()->add('returns', "Unknown return type \"{$returns}\".");

            return null;
        }

        return ['params' => $out, 'returns' => $returns];
    }

    /** "Google, amazon ,Google" -> ["Google", "amazon"]: trimmed, de-duplicated case-insensitively. */
    private function companies(string $text): array
    {
        return collect(explode(',', $text))->map(fn ($c) => trim($c))->filter()
            ->unique(fn ($c) => mb_strtolower($c))->take(12)->values()->all();
    }

    private function lines(string $text): array
    {
        return array_values(array_filter(array_map('trim', explode("\n", $text)), 'strlen'));
    }
}
