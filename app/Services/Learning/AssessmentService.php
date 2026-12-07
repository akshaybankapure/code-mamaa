<?php

namespace App\Services\Learning;

use App\Models\Assessment;
use App\Models\AssessmentAnswer;
use App\Models\Question;
use App\Models\User;
use Illuminate\Support\Collection;
use Illuminate\Support\Facades\DB;

/**
 * Adaptive-lite diagnostic: each skill starts at medium difficulty and steps up after a correct
 * answer or down after a wrong one. Two questions per skill place the learner on a 4-step ladder.
 */
class AssessmentService
{
    public function __construct(private MasteryService $mastery) {}

    public function start(User $user): Assessment
    {
        $skills = RoleSkills::for($user->target_role);

        return $user->assessments()->create([
            'role' => $user->target_role,
            'question_count' => $skills->count() * $this->perSkill(),
        ]);
    }

    public function nextQuestion(Assessment $assessment): ?Question
    {
        $answers = $assessment->answers()->with('question')->orderBy('id')->get();
        $bySkill = $answers->groupBy(fn (AssessmentAnswer $a) => $a->question->skill_id);
        $asked = $answers->pluck('question_id');

        foreach (RoleSkills::for($assessment->role) as $skill) {
            $skillAnswers = $bySkill->get($skill->id, collect());
            if ($skillAnswers->count() >= $this->perSkill()) {
                continue;
            }

            $difficulty = 2;
            if ($last = $skillAnswers->last()) {
                $d = $last->question->difficulty;
                $difficulty = $last->is_correct ? min(3, $d + 1) : max(1, $d - 1);
            }

            $question = $this->pickQuestion($skill->id, $difficulty, $asked);
            if ($question) {
                return $question;
            }
        }

        return null;
    }

    public function progress(Assessment $assessment): array
    {
        $answered = $assessment->answers()->count();

        return ['answered' => $answered, 'total' => max($answered, $assessment->question_count)];
    }

    /** @return array{is_correct: bool, answer_index: int, explanation: ?string} */
    public function answer(Assessment $assessment, Question $question, int $selected): array
    {
        $isCorrect = $selected === (int) $question->answer_index;

        $assessment->answers()->firstOrCreate(
            ['question_id' => $question->id],
            ['selected_index' => $selected, 'is_correct' => $isCorrect],
        );

        return [
            'is_correct' => $isCorrect,
            'answer_index' => (int) $question->answer_index,
            'explanation' => $question->explanation,
        ];
    }

    public function complete(Assessment $assessment): void
    {
        if ($assessment->status === 'completed') {
            return;
        }

        DB::transaction(function () use ($assessment) {
            $assessment->answers()->with('question')->orderBy('id')->get()
                ->groupBy(fn (AssessmentAnswer $a) => $a->question->skill_id)
                ->each(fn (Collection $answers, int $skillId) => $this->mastery->set(
                    $assessment->user,
                    $skillId,
                    $this->estimate($answers),
                    $answers->count(),
                ));

            $assessment->update(['status' => 'completed', 'completed_at' => now()]);
        });
    }

    /**
     * Mastery estimate from the difficulty ladder.
     * medium+hard right = 95, medium right/hard wrong = 65, medium wrong/easy right = 35, both wrong = 10.
     */
    public function estimate(Collection $answers): int
    {
        $points = 0;
        $max = 0;
        foreach ($answers as $a) {
            $d = $a->question->difficulty;
            $max += $d;
            $points += $a->is_correct ? $d : 0;
        }

        $first = $answers->first();
        if ($answers->count() === 2 && $first->question->difficulty === 2) {
            $second = $answers->last();

            return match (true) {
                $first->is_correct && $second->is_correct => 95,
                $first->is_correct => 65,
                $second->is_correct => 35,
                default => 10,
            };
        }

        return $max ? (int) round(10 + 85 * $points / $max) : 0;
    }

    private function pickQuestion(int $skillId, int $difficulty, Collection $exclude): ?Question
    {
        // Prefer the target difficulty, then the nearest one.
        foreach ([$difficulty, $difficulty - 1, $difficulty + 1, $difficulty - 2, $difficulty + 2] as $d) {
            if ($d < 1 || $d > 3) {
                continue;
            }
            $q = Question::where('skill_id', $skillId)
                ->where('type', Question::MCQ)
                ->where('difficulty', $d)
                ->whereNotIn('id', $exclude)
                ->inRandomOrder()
                ->first();
            if ($q) {
                return $q;
            }
        }

        return null;
    }

    private function perSkill(): int
    {
        return (int) config('learning.assessment.questions_per_skill', 2);
    }
}
