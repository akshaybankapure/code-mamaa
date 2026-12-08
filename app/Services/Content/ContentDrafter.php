<?php

namespace App\Services\Content;

use App\Models\Question;
use App\Models\Skill;
use App\Services\Ai\AiClient;
use App\Services\Ai\AiRateLimited;
use App\Services\Ai\JsonReply;
use Illuminate\Support\Sleep;
use Illuminate\Support\Str;
use Illuminate\Validation\ValidationException;
use RuntimeException;
use Throwable;

/**
 * Drafts course content with the configured model, for an admin to review. Nothing here
 * publishes: lessons go into the lesson's draft, questions come back as suggestions.
 *
 * Lessons follow the skill-by-skill learning path (intuition, mechanics, a worked example,
 * pitfalls, the interview angle, quick checks), so they don't read like the public library.
 */
class ContentDrafter
{
    /**
     * Seconds to wait before each retry when the provider rate-limits or fails. None for clicks in
     * the studio (the admin can just try again); long ones for the unattended artisan command.
     */
    private array $backoff = [];

    private ?int $lessonTokens = null;

    public function __construct(private AiClient $ai) {}

    /** Cap on the tokens a lesson draft may use, for models with tight per-minute output limits. */
    public function withMaxTokens(?int $tokens): static
    {
        $this->lessonTokens = $tokens ?: null;

        return $this;
    }

    public function enabled(): bool
    {
        return $this->ai->enabled();
    }

    /** Longer waits for unattended runs (the artisan command). */
    public function withBackoff(array $seconds): static
    {
        $this->backoff = $seconds;

        return $this;
    }

    /**
     * @return array{title: string, minutes: int, blocks: array}
     */
    public function draftLesson(Skill $skill, ?string $guidance = null): array
    {
        $skill->loadMissing(['track', 'lesson', 'weights']);
        $existing = $skill->lesson && ($skill->lesson->blocks ?? []) !== []
            ? LessonMarkdown::fromBlocks($skill->lesson->blocks)
            : '';

        $user = $this->context($skill)
            .($existing !== '' ? "\n\nCURRENT LESSON (keep what is correct, expand what is thin, fix what is wrong):\n".Str::limit($existing, 8000) : '')
            .($guidance ? "\n\nEDITOR'S NOTES (follow these):\n".Str::limit(trim($guidance), 1500) : '')
            ."\n\nWrite the full lesson now.";

        $reply = $this->ask([['role' => 'system', 'content' => self::lessonSystem()], ['role' => 'user', 'content' => $user]], 0.5, $this->maxTokens());

        return $this->parseLesson($reply, $skill);
    }

    /**
     * A strict technical review of a draft. Returns only real problems; an empty list means it passed.
     *
     * @return array<int, array{quote: string, problem: string, fix: string}>
     */
    public function reviewLesson(Skill $skill, string $title, array $blocks): array
    {
        $skill->loadMissing('track');
        $system = 'You are a strict senior ML engineer reviewing a lesson in an interview-prep course before it goes live. '
            .'Report only real problems: factual or technical errors, misleading simplifications, invented numbers or citations, '
            .'quiz questions whose marked answer is wrong or ambiguous, code that would not run or does the wrong thing, and maths errors. '
            .'Do not report style preferences. Mark each issue "major" if it would teach a learner something wrong or make a quiz answer wrong, '
            .'otherwise "minor" (imprecise wording, a missing caveat, a nicer example). Reply with JSON only: '
            .'{"issues": [{"severity": "major", "quote": "short exact quote from the lesson", "problem": "what is wrong", "fix": "the correction"}]} '
            .'with at most 8 issues, most serious first. Keep each quote under 15 words and each problem and fix to one sentence. '
            .'Use {"issues": []} if the lesson is correct.';
        $user = "Skill: {$skill->name} ({$skill->track->name})\n\nLESSON TITLE: {$title}\n\n".Str::limit(LessonMarkdown::fromBlocks($blocks), 12000);

        $data = JsonReply::parse($this->ask([['role' => 'system', 'content' => $system], ['role' => 'user', 'content' => $user]], 0.1, (int) config('ai.content.review_max_tokens', 3000)));
        if (! is_array($data['issues'] ?? null)) {
            throw new RuntimeException('The reviewer did not return a readable result. Try again.');
        }

        return collect($data['issues'])->filter(fn ($i) => is_array($i) && trim((string) ($i['problem'] ?? '')) !== '')
            ->take(8)
            ->map(fn ($i) => [
                'severity' => strtolower(trim((string) ($i['severity'] ?? ''))) === 'minor' ? 'minor' : 'major',
                'quote' => Str::limit(trim((string) ($i['quote'] ?? '')), 300),
                'problem' => Str::limit(trim((string) $i['problem']), 600),
                'fix' => Str::limit(trim((string) ($i['fix'] ?? '')), 600),
            ])->values()->all();
    }

    /** Applies review issues to a draft and returns the corrected lesson. */
    public function reviseLesson(Skill $skill, string $title, array $blocks, array $issues): array
    {
        $list = collect($issues)->map(fn ($i, $k) => ($k + 1).". \"{$i['quote']}\": {$i['problem']} Fix: {$i['fix']}")->implode("\n");
        $user = $this->context($skill)."\n\nDRAFT LESSON:\nTITLE: {$title}\n\n".LessonMarkdown::fromBlocks($blocks)
            ."\n\nA reviewer found these problems:\n{$list}\n\nReturn the complete corrected lesson in the same format. Change only what the fixes need.";

        $reply = $this->ask([['role' => 'system', 'content' => self::lessonSystem()], ['role' => 'user', 'content' => $user]], 0.3, $this->maxTokens());

        return $this->parseLesson($reply, $skill);
    }

    /**
     * Multiple-choice questions for the skill's question bank. Not saved: the admin adds the ones they want.
     *
     * @return array<int, array{difficulty: int, prompt: string, options: array, answer_index: int, explanation: string}>
     */
    public function suggestQuestions(Skill $skill, int $count = 5, ?string $guidance = null): array
    {
        $skill->loadMissing(['track', 'lesson', 'weights']);
        $count = max(1, min(10, $count));
        $existing = Question::where('skill_id', $skill->id)->pluck('prompt')->map(fn ($p) => '- '.Str::limit($p, 160))->implode("\n");
        $lesson = $skill->lesson && $skill->lesson->blocks ? Str::limit(LessonMarkdown::fromBlocks($skill->lesson->blocks), 5000) : '';

        $system = 'You write multiple-choice questions for an AI/ML interview-prep course. Each question tests understanding, '
            .'not trivia or wording: a scenario, a "what happens if", a trade-off or a common misconception. Exactly one option is correct; '
            .'the wrong options are plausible mistakes a candidate would make. Never invent statistics. Use $...$ for inline maths. '
            .'Reply with JSON only: {"questions": [{"difficulty": 1|2|3, "prompt": "...", "options": ["...", "...", "...", "..."], '
            .'"answer_index": 0-3, "explanation": "why the answer is right and the most tempting wrong option is wrong"}]}';
        $user = $this->context($skill)
            .($lesson !== '' ? "\n\nLESSON:\n{$lesson}" : '')
            .($existing !== '' ? "\n\nQUESTIONS ALREADY IN THE BANK (do not repeat or paraphrase these):\n{$existing}" : '')
            .($guidance ? "\n\nEDITOR'S NOTES:\n".Str::limit(trim($guidance), 800) : '')
            ."\n\nWrite {$count} new questions with mixed difficulty.";

        $data = JsonReply::parse($this->ask([['role' => 'system', 'content' => $system], ['role' => 'user', 'content' => $user]], 0.7, (int) config('ai.content.questions_max_tokens', 2500)));
        if (! is_array($data['questions'] ?? null)) {
            throw new RuntimeException('The model did not return readable questions. Try again.');
        }

        $out = [];
        foreach ($data['questions'] as $q) {
            $options = array_values(array_filter(array_map(fn ($o) => is_scalar($o) ? Str::limit(trim((string) $o), 500, '') : '', (array) ($q['options'] ?? [])), 'strlen'));
            $answer = (int) ($q['answer_index'] ?? -1);
            $prompt = trim((string) ($q['prompt'] ?? ''));
            if ($prompt === '' || count($options) < 2 || count($options) > 6 || $answer < 0 || $answer >= count($options)) {
                continue;
            }
            $out[] = [
                'difficulty' => in_array((int) ($q['difficulty'] ?? 2), [1, 2, 3], true) ? (int) $q['difficulty'] : 2,
                'prompt' => Str::limit($prompt, 3000, ''),
                'options' => $options,
                'answer_index' => $answer,
                'explanation' => Str::limit(trim((string) ($q['explanation'] ?? '')), 3000, ''),
            ];
        }
        if ($out === []) {
            throw new RuntimeException('None of the suggested questions were usable. Try again.');
        }

        return array_slice($out, 0, $count);
    }

    private function context(Skill $skill): string
    {
        $roles = collect(config('learning.roles'))
            ->filter(fn ($label, $role) => ($skill->weights->firstWhere('role', $role)?->weight ?? 0) > 0)
            ->values()->implode(', ');
        $siblings = $skill->track->skills()->where('id', '!=', $skill->id)->orderBy('position')->pluck('name')->implode(', ');

        return "COURSE TRACK: {$skill->track->name}\n"
            ."SKILL: {$skill->name}\n"
            ."SKILL SUMMARY: {$skill->summary}\n"
            .($roles !== '' ? "TARGET ROLES: {$roles}\n" : '')
            .($siblings !== '' ? "OTHER SKILLS IN THIS TRACK (have their own lessons; mention them only in passing): {$siblings}\n" : '');
    }

    private static function lessonSystem(): string
    {
        return <<<'TXT'
You write lessons for an interview-prep course that takes working software engineers to AI/ML roles. Each lesson teaches ONE skill on a learning path and should take 6-10 minutes to read (roughly 900-1400 words).

Structure:
- Start with the line "TITLE: <lesson title>".
- 4 to 6 "## " sections, in this spirit: the intuition (why it exists, an analogy), how it works (the mechanics, with a formula and/or a short Python snippet where it helps), a worked example, common mistakes, and how interviewers probe it.
- Include exactly one worked example, 1 or 2 callouts, and 2 or 3 quick checks.

Format (use exactly this syntax):
- Section headings: "## Heading" (or "### Subheading").
- Normal Markdown for paragraphs, lists and tables. Inline maths as $...$.
- Display equations on their own lines: $$ ... $$
- Code: fenced blocks with a language, e.g. ```python
- Callouts: a line "> [!TIP] Optional title" followed by lines starting with "> ". Kinds: NOTE, TIP, WARNING (common mistake), KEY (key idea), INTERVIEW (how it is asked).
- Worked example:
:::example Example title
The problem statement.
---
The step-by-step solution.
:::
- Quick check (exactly one [x]):
:::quiz
Q: The question?
- [ ] wrong option
- [x] right option
- [ ] wrong option
- [ ] wrong option
Explanation: why the right option is right.
:::

Rules:
- Accuracy beats coverage. Never invent statistics, benchmark numbers, paper results, dates or quotes; leave out anything you are not sure of.
- Be concrete and practical; prefer a small example over abstract prose.
- No H1, no preamble or closing remarks, nothing outside the lesson.
TXT;
    }

    private function parseLesson(string $reply, Skill $skill): array
    {
        $reply = trim(preg_replace('/^```(?:markdown|md)?\s*\n(.*)\n```\s*$/s', '$1', trim($reply)));
        $title = $skill->name;
        if (preg_match('/^\s*TITLE:\s*(.+)$/mi', $reply, $m)) {
            $title = Str::limit(trim($m[1], ' *#"'), 200, '');
            $reply = preg_replace('/^\s*TITLE:.*$/mi', '', $reply, 1);
        }
        $blocks = array_map(function ($b) {
            if (isset($b['title']) && is_string($b['title'])) {
                $b['title'] = trim(preg_replace('/\*\*|__|`/', '', $b['title']), " *_\t");
            }
            // A model sometimes writes a whole sentence where a short title goes: keep it as body text.
            if (in_array($b['type'] ?? null, ['callout', 'example'], true) && mb_strlen((string) ($b['title'] ?? '')) > 120) {
                $key = $b['type'] === 'callout' ? 'text' : 'problem';
                $b[$key] = trim($b['title']."\n\n".($b[$key] ?? ''));
                $b['title'] = '';
            }

            return $b;
        }, LessonMarkdown::toBlocks($reply));
        try {
            $blocks = LessonBlocks::clean($blocks);
        } catch (ValidationException $e) {
            throw new RuntimeException('The model returned a lesson that does not fit the format: '.collect($e->errors())->flatten()->first());
        }
        $blocks = array_values(array_filter($blocks, fn ($b) => ! ($b['type'] === 'quiz' && count($b['options']) < 2)));
        if (count(array_filter($blocks, fn ($b) => $b['type'] !== 'divider')) < 3) {
            throw new RuntimeException('The model returned too little to use as a lesson. Try again.');
        }

        return ['title' => $title, 'minutes' => LessonBlocks::estimateMinutes($blocks), 'blocks' => $blocks];
    }

    private function maxTokens(): int
    {
        return $this->lessonTokens ?? (int) config('ai.content.max_tokens', 4000);
    }

    private function ask(array $messages, float $temperature, int $maxTokens): string
    {
        if (! $this->ai->enabled()) {
            throw new RuntimeException('AI drafting needs a model. Set AI_BASE_URL, AI_API_KEY and AI_MODEL.');
        }
        $attempt = 0;
        while (true) {
            try {
                $reply = $this->ai->chat($messages, $temperature, $maxTokens);
                if (trim($reply) === '') {
                    throw new RuntimeException('The model returned an empty reply.');
                }

                return $reply;
            } catch (Throwable $e) {
                // A spent daily quota will not come back within any backoff; give up straight away.
                if ($attempt >= count($this->backoff) || ($e instanceof AiRateLimited && $e->quotaSpent())) {
                    throw $e instanceof AiRateLimited ? $e : new RuntimeException('The AI request failed: '.Str::limit($e->getMessage(), 200), 0, $e);
                }
                $wait = $this->backoff[$attempt++];
                Sleep::for($e instanceof AiRateLimited ? max($wait, $e->retryAfter) : $wait)->seconds();
            }
        }
    }
}
