<?php

namespace App\Http\Controllers\Admin\Content;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Question;
use App\Models\Skill;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Validation\Validator;

class QuestionController extends Controller
{
    public function store(Request $request, Skill $skill): RedirectResponse
    {
        $question = Question::create(['skill_id' => $skill->id] + $this->validated($request));
        AdminAction::record('content.question_created', $question, ['skill' => $skill->slug]);

        return back()->with('status', 'Question added.');
    }

    public function update(Request $request, Question $question): RedirectResponse
    {
        $question->update($this->validated($request));
        AdminAction::record('content.question_updated', $question, ['skill' => $question->skill->slug]);

        return back()->with('status', 'Question saved.');
    }

    public function destroy(Question $question): RedirectResponse
    {
        if ($question->assessmentAnswers()->exists() || $question->practiceAttempts()->exists()) {
            return back()->with('error', 'Learners have answered this question, so it is kept for their history. Edit it instead.');
        }
        AdminAction::record('content.question_deleted', $question, ['skill' => $question->skill->slug, 'prompt' => mb_substr($question->prompt, 0, 120)]);
        $question->delete();

        return back()->with('status', 'Question deleted.');
    }

    private function validated(Request $request): array
    {
        $data = $request->validate([
            'type' => ['required', 'in:'.Question::MCQ.','.Question::EXPLAIN],
            'difficulty' => ['required', 'integer', 'min:1', 'max:3'],
            'prompt' => ['required', 'string', 'max:3000'],
            'options' => ['array', 'max:6'],
            'options.*' => ['nullable', 'string', 'max:500'],
            'answer_index' => ['nullable', 'integer', 'min:0', 'max:5'],
            'explanation' => ['nullable', 'string', 'max:3000'],
            'rubric' => ['array', 'max:10'],
            'rubric.*' => ['nullable', 'string', 'max:300'],
        ]);

        $clean = fn ($list) => array_values(array_filter(array_map(fn ($v) => trim((string) $v), $list ?? []), fn ($v) => $v !== ''));

        if ($data['type'] === Question::MCQ) {
            // Drop blank options, keeping the marked answer pointing at the same text.
            $options = [];
            $answer = null;
            foreach ($data['options'] ?? [] as $i => $text) {
                if (trim((string) $text) === '') {
                    continue;
                }
                if ($i === ($data['answer_index'] ?? -1)) {
                    $answer = count($options);
                }
                $options[] = trim((string) $text);
            }
            validator([], [])->after(function (Validator $v) use ($options, $answer) {
                if (count($options) < 2) {
                    $v->errors()->add('options', 'Add at least two options.');
                }
                if ($answer === null || $answer >= count($options)) {
                    $v->errors()->add('answer_index', 'Mark the correct option.');
                }
            })->validate();

            return [
                'type' => Question::MCQ, 'difficulty' => $data['difficulty'], 'prompt' => trim($data['prompt']),
                'options' => $options, 'answer_index' => $answer, 'explanation' => trim($data['explanation'] ?? '') ?: null, 'rubric' => null,
            ];
        }

        $rubric = $clean($data['rubric'] ?? []);
        if (count($rubric) < 2) {
            validator([], [])->after(fn (Validator $v) => $v->errors()->add('rubric', 'List at least two points a strong answer covers.'))->validate();
        }

        return [
            'type' => Question::EXPLAIN, 'difficulty' => $data['difficulty'], 'prompt' => trim($data['prompt']),
            'options' => null, 'answer_index' => null, 'explanation' => trim($data['explanation'] ?? '') ?: null, 'rubric' => $rubric,
        ];
    }
}
