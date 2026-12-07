<?php

namespace App\Http\Controllers;

use App\Models\MockInterview;
use App\Services\Learning\MockInterviewService;
use App\Services\Learning\ReadinessService;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

class MockInterviewController extends Controller
{
    public function __construct(private MockInterviewService $service) {}

    public function index(Request $request, ReadinessService $readiness): Response
    {
        $user = $request->user();

        return Inertia::render('Mocks/Index', [
            'rounds' => $readiness->roundsFor($user->target_role),
            'selected' => $request->query('round'),
            'history' => $user->mockInterviews()->latest()->take(20)->get()->map(fn ($m) => [
                'id' => $m->id,
                'round' => $m->roundLabel(),
                'status' => $m->status,
                'score' => $m->score,
                'date' => $m->created_at->toDateString(),
            ]),
        ]);
    }

    public function store(Request $request, ReadinessService $readiness): RedirectResponse
    {
        $data = $request->validate([
            'round_type' => ['required', Rule::in(array_keys($readiness->roundsFor($request->user()->target_role)))],
        ]);

        $mock = $this->service->start($request->user(), $data['round_type']);

        return redirect()->route('mocks.show', $mock);
    }

    public function show(Request $request, MockInterview $mock): Response
    {
        $this->authorizeOwner($request, $mock);

        return Inertia::render('Mocks/Show', [
            'mock' => [
                'id' => $mock->id,
                'round' => $mock->roundLabel(),
                'status' => $mock->status,
                'score' => $mock->score,
                'scorecard' => $mock->scorecard,
                'total_questions' => count($mock->question_ids ?? []),
            ],
            'messages' => $mock->messages->map->only(['id', 'role', 'content']),
        ]);
    }

    public function reply(Request $request, MockInterview $mock): RedirectResponse
    {
        $this->authorizeOwner($request, $mock);
        abort_if($mock->status === 'completed', 409);

        $data = $request->validate(['answer' => ['required', 'string', 'min:2', 'max:5000']]);
        $this->service->reply($mock, $data['answer']);

        return redirect()->route('mocks.show', $mock);
    }

    public function finish(Request $request, MockInterview $mock): RedirectResponse
    {
        $this->authorizeOwner($request, $mock);
        $this->service->finish($mock);

        return redirect()->route('mocks.show', $mock);
    }

    private function authorizeOwner(Request $request, MockInterview $mock): void
    {
        abort_unless($mock->user_id === $request->user()->id, 403);
    }
}
