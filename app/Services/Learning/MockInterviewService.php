<?php

namespace App\Services\Learning;

use App\Models\MockInterview;
use App\Models\Question;
use App\Models\Skill;
use App\Models\User;
use App\Services\Ai\AiClient;
use Illuminate\Support\Collection;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Facades\Log;
use Throwable;

/**
 * Runs a text mock interview. The structure is fixed (N questions, each with one follow-up) so
 * scoring stays comparable between sessions; the AI model, when configured, writes the
 * interviewer's wording and probes what the candidate left out.
 */
class MockInterviewService
{
    public function __construct(
        private AiClient $ai,
        private AnswerGrader $grader,
        private MasteryService $mastery,
    ) {}

    public function start(User $user, string $roundType): MockInterview
    {
        $questions = $this->pickQuestions($user, $roundType);

        return DB::transaction(function () use ($user, $roundType, $questions) {
            $mock = $user->mockInterviews()->create([
                'round_type' => $roundType,
                'question_ids' => $questions->pluck('id')->all(),
            ]);

            $label = $mock->roundLabel();
            $first = $questions->first();
            $opening = $this->say(
                $mock,
                "Open a {$label} interview. Greet the candidate in one sentence, then ask exactly this question in your own words: \"{$first->prompt}\"",
                "Hi, thanks for joining. This is the {$label} round, with {$questions->count()} questions, and I'll ask a follow-up on each. Let's start.\n\n{$first->prompt}",
            );
            $mock->messages()->create(['role' => 'interviewer', 'content' => $opening]);

            return $mock;
        });
    }

    /** Record the candidate's turn and add the interviewer's next turn. Returns true when the interview is over. */
    public function reply(MockInterview $mock, string $answer): bool
    {
        $mock->messages()->create(['role' => 'candidate', 'content' => $answer]);

        $questions = $this->questions($mock);
        $turn = $mock->messages()->where('role', 'candidate')->count(); // 1-based
        $qIndex = intdiv($turn - 1, 2);
        $isFollowUpDue = $turn % 2 === 1;
        $current = $questions[$qIndex];

        if ($isFollowUpDue) {
            $grade = $this->grader->gradeOffline($answer, $current->rubric ?? []);
            $gap = $grade['missed'][0] ?? null;
            $text = $this->say(
                $mock,
                "The candidate answered: \"{$answer}\" to the question \"{$current->prompt}\". "
                .($gap ? "They did not cover: \"{$gap}\". Ask one probing follow-up that would draw this out without giving the answer away." : 'Ask one harder follow-up about trade-offs or failure modes.'),
                $gap
                    ? 'Let me push on that a little. What would a strong answer add here, especially around the trade-offs or the part you skipped?'
                    : 'Good. Now tell me how this breaks in practice: what trade-offs or failure modes would you watch for?',
            );
            $mock->messages()->create(['role' => 'interviewer', 'content' => $text]);

            return false;
        }

        $next = $questions[$qIndex + 1] ?? null;
        if (! $next) {
            $this->finish($mock);

            return true;
        }

        $text = $this->say(
            $mock,
            "Briefly acknowledge the candidate's last answer without grading it, then ask exactly this next question in your own words: \"{$next->prompt}\"",
            "Thanks. Next question.\n\n{$next->prompt}",
        );
        $mock->messages()->create(['role' => 'interviewer', 'content' => $text]);

        return false;
    }

    /** Grade every question from the candidate's answers and close the interview. */
    public function finish(MockInterview $mock): void
    {
        if ($mock->status === 'completed') {
            return;
        }

        $answers = $mock->messages()->where('role', 'candidate')->pluck('content')->values();
        $items = [];

        foreach ($this->questions($mock) as $i => $question) {
            $text = trim(($answers[$i * 2] ?? '').' '.($answers[$i * 2 + 1] ?? ''));
            $grade = $text === ''
                ? ['score' => 0, 'covered' => [], 'missed' => collect($question->rubric)->pluck('point')->all(), 'comment' => 'Not answered.', 'graded_by' => 'none']
                : $this->grader->gradeExplanation($question, $text);

            if ($text !== '') {
                $this->mastery->record($mock->user, $question->skill_id, $grade['score']);
            }

            $items[] = ['question' => $question->prompt, 'skill' => $question->skill->name] + $grade;
        }

        $score = (int) round(collect($items)->avg('score'));
        $mock->update([
            'status' => 'completed',
            'score' => $score,
            'completed_at' => now(),
            'scorecard' => [
                'items' => $items,
                'verdict' => match (true) {
                    $score >= 75 => 'Hire signal: answers were complete and well structured.',
                    $score >= 50 => 'Borderline: solid in places, but key points were missing.',
                    default => 'No hire yet: review the missed points below and retry this round.',
                },
            ],
        ]);
    }

    /** @return Collection<int, Question> in interview order */
    public function questions(MockInterview $mock): Collection
    {
        $byId = Question::with('skill')->whereIn('id', $mock->question_ids ?? [])->get()->keyBy('id');

        return collect($mock->question_ids)->filter(fn ($id) => $byId->has($id))->map(fn ($id) => $byId[$id])->values();
    }

    /** Probe weak spots: prefer the learner's lowest-mastery skills in the round's tracks. */
    private function pickQuestions(User $user, string $roundType): Collection
    {
        $tracks = config("learning.rounds.{$roundType}.tracks", []);
        $count = (int) config('learning.mock.questions_per_round', 3);
        $mastery = $this->mastery->forUser($user);
        $recent = $user->mockInterviews()->latest()->take(3)->pluck('question_ids')->flatten();

        $skills = Skill::whereHas('track', fn ($q) => $q->whereIn('slug', $tracks))->get()
            ->sortBy(fn ($s) => [$mastery->get($s->id, 0), random_int(0, 100)])
            ->values();

        $picked = collect();
        foreach ($skills as $skill) {
            if ($picked->count() >= $count) {
                break;
            }
            $q = Question::where('skill_id', $skill->id)->where('type', Question::EXPLAIN)
                ->whereNotIn('id', $recent)->inRandomOrder()->first()
                ?? Question::where('skill_id', $skill->id)->where('type', Question::EXPLAIN)->inRandomOrder()->first();
            if ($q) {
                $picked->push($q);
            }
        }

        return $picked;
    }

    /** Ask the AI interviewer to phrase a turn; fall back to the scripted text. */
    private function say(MockInterview $mock, string $instruction, string $fallback): string
    {
        if (! $this->ai->enabled()) {
            return $fallback;
        }

        try {
            $user = $mock->user;
            $role = config("learning.roles.{$user->target_role}");
            $history = $mock->messages()->get()->map(fn ($m) => [
                'role' => $m->role === 'interviewer' ? 'assistant' : 'user',
                'content' => $m->content,
            ])->all();

            $reply = $this->ai->chat([
                ['role' => 'system', 'content' => "You are a senior interviewer at a top tech company running a {$mock->roundLabel()} round for a {$user->seniority} {$role} candidate. "
                    .'Be concise and professional, one question at a time, never reveal answers or scores. Reply with only what you would say.'],
                ...$history,
                ['role' => 'user', 'content' => '[Interviewer instruction, not from the candidate] '.$instruction],
            ], 0.5, 300);

            return $reply !== '' ? $reply : $fallback;
        } catch (Throwable $e) {
            Log::warning('AI interviewer failed, using scripted turn', ['error' => $e->getMessage()]);

            return $fallback;
        }
    }
}
