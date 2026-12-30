<?php

namespace App\Services\Learning;

use App\Models\Question;
use App\Services\Ai\AiClient;
use App\Services\Ai\JsonReply;
use Illuminate\Support\Facades\Log;
use Illuminate\Support\Str;
use Throwable;

/**
 * Grades free-text "explain it" answers against a question's rubric.
 * Uses the configured AI model when available, otherwise a transparent keyword-coverage heuristic.
 */
class AnswerGrader
{
    public function __construct(private AiClient $ai) {}

    /**
     * @return array{score: int, covered: array<int, string>, missed: array<int, string>, comment: string, graded_by: string}
     */
    public function gradeExplanation(Question $question, string $answer): array
    {
        $rubric = $question->rubric ?? [];

        if ($this->ai->enabled()) {
            try {
                return $this->gradeWithAi($question, $answer, $rubric);
            } catch (Throwable $e) {
                Log::warning('AI grading failed, using offline grader', ['error' => $e->getMessage()]);
            }
        }

        return $this->gradeOffline($answer, $rubric);
    }

    private function gradeWithAi(Question $question, string $answer, array $rubric): array
    {
        $points = collect($rubric)->map(fn ($p, $i) => ($i + 1).'. '.$p['point'])->implode("\n");

        $reply = $this->ai->chat([
            ['role' => 'system', 'content' => 'You are a strict but fair senior AI/ML interviewer grading a candidate\'s spoken-style answer. '
                .'Judge only against the rubric. Reply with JSON only: {"covered":[rubric numbers],"score":0-100,"comment":"two sentences of specific feedback"}.'],
            ['role' => 'user', 'content' => "Question: {$question->prompt}\n\nRubric points:\n{$points}\n\nCandidate answer:\n{$answer}"],
        ]);

        $data = JsonReply::parse($reply) ?? throw new \RuntimeException('Unparseable grading reply');
        // Without a usable score, let the offline grader take over instead of recording a zero.
        if (! is_numeric($data['score'] ?? null)) {
            throw new \RuntimeException('Grading reply has no numeric score');
        }
        $coveredIdx = collect($data['covered'] ?? [])->map(fn ($n) => (int) $n - 1)->filter(fn ($i) => isset($rubric[$i]));

        return [
            'score' => max(0, min(100, (int) $data['score'])),
            'covered' => $coveredIdx->map(fn ($i) => $rubric[$i]['point'])->values()->all(),
            'missed' => collect($rubric)->keys()->diff($coveredIdx)->map(fn ($i) => $rubric[$i]['point'])->values()->all(),
            'comment' => (string) ($data['comment'] ?? ''),
            'graded_by' => 'ai',
        ];
    }

    /** A rubric point counts as covered when the answer mentions any of its keywords. */
    public function gradeOffline(string $answer, array $rubric): array
    {
        $text = Str::lower($answer);
        $covered = [];
        $missed = [];

        foreach ($rubric as $point) {
            $hit = collect($point['keywords'] ?? [])->contains(fn ($k) => Str::contains($text, Str::lower($k)));
            $hit ? $covered[] = $point['point'] : $missed[] = $point['point'];
        }

        $total = max(1, count($rubric));
        $score = (int) round(count($covered) / $total * 100);
        // Very short answers rarely show real understanding.
        if (str_word_count($answer) < 15) {
            $score = (int) round($score * 0.6);
        }

        $comment = match (true) {
            $score >= 80 => 'Strong answer: you hit the points interviewers listen for.',
            $score >= 50 => 'Partly there. Add the missing points below to make the answer interview-ready.',
            default => 'This needs work. Review the lesson, then try explaining it again in your own words.',
        };

        return [
            'score' => $score,
            'covered' => $covered,
            'missed' => $missed,
            'comment' => $comment.' (Graded offline by keyword coverage.)',
            'graded_by' => 'offline',
        ];
    }
}
