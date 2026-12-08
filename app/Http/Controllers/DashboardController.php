<?php

namespace App\Http\Controllers;

use App\Models\DsaProblem;
use App\Services\Learning\ActivityService;
use App\Services\Learning\ReadinessService;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class DashboardController extends Controller
{
    public function __invoke(Request $request, ReadinessService $readiness, ActivityService $activity): Response
    {
        $user = $request->user();

        return Inertia::render('Dashboard', [
            'role' => config("learning.roles.{$user->target_role}"),
            'interviewDate' => $user->interview_date?->toDateString(),
            'hasAssessment' => (bool) $user->latestCompletedAssessment(),
            'inProgressAssessment' => $user->assessments()->where('status', 'in_progress')->latest()->value('id'),
            'readiness' => $readiness->forUser($user),
            'activity' => $activity->forUser($user),
            'dailyProblem' => $this->dailyProblem($user),
            'recentMocks' => $user->mockInterviews()->where('status', 'completed')->latest('completed_at')->take(5)->get()
                ->map(fn ($m) => ['id' => $m->id, 'round' => $m->roundLabel(), 'score' => $m->score, 'date' => $m->completed_at->toDateString()]),
        ]);
    }

    /** One unsolved coding problem per day, the same all day, so there is always a quick win to pick up. */
    private function dailyProblem($user): ?array
    {
        $solved = $user->dsaSubmissions()->where('status', 'accepted')->pluck('dsa_problem_id');
        $open = DsaProblem::published()->whereNotIn('id', $solved)->orderBy('position')->orderBy('id')->get(['slug', 'title', 'difficulty', 'topics']);
        if ($open->isEmpty()) {
            return null;
        }
        $p = $open[now(config('learning.activity.timezone'))->dayOfYear % $open->count()];

        return ['slug' => $p->slug, 'title' => $p->title, 'difficulty' => $p->difficulty, 'topics' => array_slice($p->topics ?? [], 0, 2)];
    }
}
