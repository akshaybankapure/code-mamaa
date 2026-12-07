<?php

namespace App\Http\Controllers;

use App\Models\Assessment;
use App\Models\Question;
use App\Services\Learning\AssessmentService;
use App\Services\Learning\MasteryService;
use App\Services\Learning\RoleSkills;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class AssessmentController extends Controller
{
    public function __construct(private AssessmentService $service) {}

    public function start(Request $request): RedirectResponse
    {
        $user = $request->user();
        $assessment = $user->assessments()->where('status', 'in_progress')->where('role', $user->target_role)->latest()->first()
            ?? $this->service->start($user);

        return redirect()->route('assessment.show', $assessment);
    }

    public function show(Request $request, Assessment $assessment): Response|RedirectResponse
    {
        $this->authorizeOwner($request, $assessment);

        if ($assessment->status === 'completed') {
            return redirect()->route('assessment.result', $assessment);
        }

        $question = $this->service->nextQuestion($assessment);
        if (! $question) {
            $this->service->complete($assessment);

            return redirect()->route('assessment.result', $assessment);
        }

        $question->load('skill.track');

        return Inertia::render('Assessment/Take', [
            'assessmentId' => $assessment->id,
            'question' => $question->toPublic() + ['track' => $question->skill->track->name],
            'progress' => $this->service->progress($assessment),
        ]);
    }

    public function answer(Request $request, Assessment $assessment): RedirectResponse
    {
        $this->authorizeOwner($request, $assessment);
        abort_if($assessment->status === 'completed', 409);

        $data = $request->validate([
            'question_id' => ['required', 'integer', 'exists:questions,id'],
            'selected_index' => ['required', 'integer', 'min:0', 'max:9'],
        ]);

        $question = Question::findOrFail($data['question_id']);
        $result = $this->service->answer($assessment, $question, $data['selected_index']);

        return back()->with('feedback', $result + ['question_id' => $question->id]);
    }

    public function finish(Request $request, Assessment $assessment): RedirectResponse
    {
        $this->authorizeOwner($request, $assessment);
        $this->service->complete($assessment);

        return redirect()->route('assessment.result', $assessment);
    }

    public function result(Request $request, Assessment $assessment, MasteryService $mastery): Response
    {
        $this->authorizeOwner($request, $assessment);
        $levels = $mastery->forUser($request->user());

        $skills = RoleSkills::for($assessment->role)->map(fn ($s) => [
            'slug' => $s->slug,
            'name' => $s->name,
            'track' => $s->track->name,
            'weight' => $s->weight,
            'mastery' => $levels->get($s->id),
        ]);

        return Inertia::render('Assessment/Result', [
            'role' => config("learning.roles.{$assessment->role}"),
            'correct' => $assessment->answers()->where('is_correct', true)->count(),
            'answered' => $assessment->answers()->count(),
            'tracks' => $skills->groupBy('track')->map(fn ($set, $name) => ['name' => $name, 'skills' => $set->values()])->values(),
        ]);
    }

    private function authorizeOwner(Request $request, Assessment $assessment): void
    {
        abort_unless($assessment->user_id === $request->user()->id, 403);
    }
}
