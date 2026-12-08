<?php

namespace App\Http\Controllers;

use App\Models\DsaProblem;
use App\Models\Skill;
use App\Services\Learning\Tutor;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Cache;
use Illuminate\Validation\Rule;

class TutorController extends Controller
{
    public function lesson(Request $request, Skill $skill, Tutor $tutor): JsonResponse
    {
        $input = $this->validated($request, Tutor::LESSON_MODES);
        if ($limited = $this->overQuota($request)) {
            return $limited;
        }
        $skill->load('lesson');
        $level = config('learning.seniorities.'.$request->user()->seniority);
        $role = config('learning.roles.'.$request->user()->target_role);

        return response()->json($this->withQuota($request, $tutor->forLesson($skill, $input, trim("{$level} {$role}") ?: null)));
    }

    public function problem(Request $request, DsaProblem $problem, Tutor $tutor): JsonResponse
    {
        abort_unless($problem->is_published || $request->user()->isStaff(), 404);
        $input = $this->validated($request, Tutor::DSA_MODES);
        if ($limited = $this->overQuota($request)) {
            return $limited;
        }
        $solved = $request->user()->dsaSubmissions()->where('dsa_problem_id', $problem->id)->where('status', 'accepted')->exists();

        return response()->json($this->withQuota($request, $tutor->forProblem($problem, $input, $solved)));
    }

    private function validated(Request $request, array $modes): array
    {
        $data = $request->validate([
            'mode' => ['required', Rule::in($modes)],
            'message' => ['nullable', 'string', 'max:2000', 'required_if:mode,ask'],
            'selection' => ['nullable', 'string', 'max:2000'],
            'code' => ['nullable', 'string', 'max:20000'],
            'language' => ['nullable', 'string', 'max:20'],
            'result' => ['nullable', 'string', 'max:4000'],
            'history' => ['nullable', 'array', 'max:20'],
            'history.*.role' => ['required', 'in:user,assistant'],
            'history.*.content' => ['required', 'string', 'max:8000'],
        ]);
        $data['history'] ??= [];

        return $data;
    }

    private function key(Request $request): string
    {
        return 'tutor:'.$request->user()->id.':'.now()->toDateString();
    }

    private function overQuota(Request $request): ?JsonResponse
    {
        $limit = (int) config('ai.tutor.daily_limit', 40);
        if ($limit > 0 && (int) Cache::get($this->key($request), 0) >= $limit) {
            return response()->json(['message' => "You've used today's {$limit} tutor questions. They reset at midnight."], 429);
        }

        return null;
    }

    private function withQuota(Request $request, array $answer): array
    {
        $key = $this->key($request);
        Cache::add($key, 0, now()->endOfDay());
        $used = Cache::increment($key);

        return $answer + ['remaining' => max(0, (int) config('ai.tutor.daily_limit', 40) - (int) $used)];
    }
}
