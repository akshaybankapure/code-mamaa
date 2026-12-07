<?php

namespace App\Http\Controllers;

use App\Services\Learning\ReadinessService;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class DashboardController extends Controller
{
    public function __invoke(Request $request, ReadinessService $readiness): Response
    {
        $user = $request->user();

        return Inertia::render('Dashboard', [
            'role' => config("learning.roles.{$user->target_role}"),
            'interviewDate' => $user->interview_date?->toDateString(),
            'hasAssessment' => (bool) $user->latestCompletedAssessment(),
            'inProgressAssessment' => $user->assessments()->where('status', 'in_progress')->latest()->value('id'),
            'readiness' => $readiness->forUser($user),
            'recentMocks' => $user->mockInterviews()->where('status', 'completed')->latest('completed_at')->take(5)->get()
                ->map(fn ($m) => ['id' => $m->id, 'round' => $m->roundLabel(), 'score' => $m->score, 'date' => $m->completed_at->toDateString()]),
        ]);
    }
}
