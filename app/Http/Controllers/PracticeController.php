<?php

namespace App\Http\Controllers;

use App\Models\Question;
use App\Models\Skill;
use App\Services\Learning\AnswerGrader;
use App\Services\Learning\MasteryService;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class PracticeController extends Controller
{
    public function show(Request $request, Skill $skill, MasteryService $mastery): Response
    {
        $skill->load('track');
        $level = $mastery->forUser($request->user())->get($skill->id, 0);
        $difficulty = $level < 40 ? 1 : ($level < 70 ? 2 : 3);

        $pinned = $request->integer('q') ?: null;
        $lastId = $request->user()->practiceAttempts()->latest('id')->value('question_id');
        $question = ($pinned ? Question::where('skill_id', $skill->id)->find($pinned) : null)
            ?? Question::where('skill_id', $skill->id)
                ->when($lastId, fn ($q) => $q->where('id', '!=', $lastId))
                ->orderByRaw('ABS(CAST(difficulty AS SIGNED) - ?)', [$difficulty])
                ->inRandomOrder()
                ->first();
        abort_unless($question, 404);

        return Inertia::render('Practice', [
            'skill' => ['slug' => $skill->slug, 'name' => $skill->name, 'track' => $skill->track->name],
            'mastery' => $level,
            'question' => $question->toPublic(),
        ]);
    }

    public function store(Request $request, AnswerGrader $grader, MasteryService $mastery): RedirectResponse
    {
        $data = $request->validate([
            'question_id' => ['required', 'integer', 'exists:questions,id'],
            'source' => ['required', 'in:practice,lesson_check'],
            'selected_index' => ['nullable', 'integer', 'min:0', 'max:9'],
            'answer' => ['nullable', 'string', 'max:5000'],
        ]);

        $question = Question::findOrFail($data['question_id']);

        if ($question->type === Question::MCQ) {
            $request->validate(['selected_index' => ['required']]);
            $correct = (int) $data['selected_index'] === (int) $question->answer_index;
            $feedback = [
                'score' => $correct ? 100 : 0,
                'is_correct' => $correct,
                'answer_index' => (int) $question->answer_index,
                'comment' => $question->explanation,
            ];
            $answer = (string) $data['selected_index'];
        } else {
            $request->validate(['answer' => ['required', 'string', 'min:3']]);
            $feedback = $grader->gradeExplanation($question, $data['answer']);
            $answer = $data['answer'];
        }

        $request->user()->practiceAttempts()->create([
            'question_id' => $question->id,
            'source' => $data['source'],
            'answer' => $answer,
            'score' => $feedback['score'],
            'feedback' => $feedback,
        ]);

        $feedback['mastery'] = $mastery->record($request->user(), $question->skill_id, $feedback['score']);

        $route = $data['source'] === 'lesson_check' ? 'lessons.show' : 'practice.show';

        return redirect()
            ->route($route, ['skill' => $question->skill->slug, 'q' => $question->id])
            ->with('feedback', $feedback + ['question_id' => $question->id]);
    }
}
