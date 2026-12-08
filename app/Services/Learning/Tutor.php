<?php

namespace App\Services\Learning;

use App\Models\DsaProblem;
use App\Models\Lesson;
use App\Models\Skill;
use App\Services\Ai\AiClient;
use App\Services\Ai\AiRateLimited;
use Illuminate\Support\Str;
use Throwable;

/**
 * The AI tutor: answers a learner's question about the lesson or coding problem in front of them,
 * grounded in that page's content. Falls back to content-based answers when no model is configured.
 */
class Tutor
{
    public const LESSON_MODES = ['ask', 'simpler', 'example', 'quiz', 'interview', 'selection'];

    public const DSA_MODES = ['ask', 'hint', 'review', 'debug', 'complexity'];

    private const CONTEXT_CHARS = 6000;

    public function __construct(private AiClient $ai) {}

    /**
     * @param  array{mode: string, message?: ?string, selection?: ?string, code?: ?string, language?: ?string, result?: ?string, history?: array}  $input
     * @return array{reply: string, offline: bool}
     */
    public function forLesson(Skill $skill, array $input, ?string $level): array
    {
        $lesson = $skill->lesson;
        $material = $lesson && $lesson->isPublished() ? self::lessonText($lesson) : (string) $skill->summary;
        $ask = match ($input['mode']) {
            'simpler' => 'Explain the core idea of this lesson more simply, with an everyday analogy, in under 150 words.',
            'example' => 'Give one concrete, worked example (numbers or a tiny code snippet) that makes this lesson click.',
            'quiz' => 'Ask me 3 short interview-style questions on this lesson, one at a time is not needed: list all 3, numbered, without answers. Say I can reply with my answers for feedback.',
            'interview' => 'How do interviewers probe this topic for my target role? Give 3 likely questions and what a strong answer must mention.',
            'selection' => 'Explain this part of the lesson: "'.Str::limit(trim((string) ($input['selection'] ?? '')), 600).'"',
            default => trim((string) ($input['message'] ?? '')),
        };

        $system = "You are a sharp, friendly AI/ML interview coach inside a learning app. The learner is studying \"{$skill->name}\""
            .($level ? " and is targeting {$level} roles" : '').'. '
            .'Ground your answers in the lesson below; you may add standard knowledge, but never contradict it. '
            .'Be concise (under 250 words unless asked), use Markdown, $...$ for inline maths and fenced code blocks. '
            .'If the question is unrelated to AI, ML, data or interviews, steer back briefly.'
            ."\n\nLESSON:\n".Str::limit($material, self::CONTEXT_CHARS);

        $offline = fn () => $this->offlineLesson($skill, $lesson, $input['mode']);

        return $this->run($system, $input['history'] ?? [], $ask, $offline);
    }

    public function forProblem(DsaProblem $problem, array $input, bool $solved): array
    {
        $code = Str::limit((string) ($input['code'] ?? ''), 6000);
        $lang = (string) ($input['language'] ?? 'code');
        $result = Str::limit((string) ($input['result'] ?? ''), 1500);
        $ask = match ($input['mode']) {
            'hint' => 'Give me the next small hint only. Do not give code or the full algorithm.',
            'review' => "Review my {$lang} solution: correctness risks, edge cases, and readability. Point to lines, don't rewrite it all.\n\n```{$lang}\n{$code}\n```",
            'debug' => "My {$lang} code fails. Explain the most likely cause and how to find it, without writing the fixed solution.\n\nResult:\n{$result}\n\n```{$lang}\n{$code}\n```",
            'complexity' => "What is the time and space complexity of my {$lang} code, and can it be improved? Explain in interview style.\n\n```{$lang}\n{$code}\n```",
            default => trim((string) ($input['message'] ?? '')).($code !== '' ? "\n\nMy current {$lang} code:\n```{$lang}\n{$code}\n```" : ''),
        };

        $system = 'You are a coding interview coach inside a practice app, like a senior engineer pairing with the learner. '
            .($solved
                ? 'The learner has already solved this problem, so you may discuss full solutions and alternatives. '
                : 'The learner has NOT solved it yet: never write a complete solution or the full algorithm; guide with questions, hints and small, focused corrections. ')
            .'Be concise (under 200 words), use Markdown and fenced code for short snippets only.'
            ."\n\nPROBLEM: {$problem->title} (".([1 => 'Easy', 2 => 'Medium', 3 => 'Hard'][$problem->difficulty] ?? '').")\nTopics: ".implode(', ', $problem->topics ?? [])
            ."\n".Str::limit((string) $problem->statement, 3000);

        $offline = fn () => $this->offlineProblem($problem, $input['mode']);

        return $this->run($system, $input['history'] ?? [], $ask, $offline);
    }

    private function run(string $system, array $history, string $ask, callable $offline): array
    {
        if (! $this->ai->enabled()) {
            return ['reply' => $offline(), 'offline' => true];
        }

        $messages = [['role' => 'system', 'content' => $system]];
        foreach (array_slice($history, -(int) config('ai.tutor.history', 6)) as $m) {
            if (in_array($m['role'] ?? null, ['user', 'assistant'], true) && is_string($m['content'] ?? null)) {
                $messages[] = ['role' => $m['role'], 'content' => Str::limit($m['content'], 1500)];
            }
        }
        $messages[] = ['role' => 'user', 'content' => $ask];

        try {
            $reply = trim($this->ai->chat($messages, null, (int) config('ai.tutor.max_tokens', 1200)));

            return $reply !== '' ? ['reply' => $reply, 'offline' => false] : ['reply' => $offline(), 'offline' => true];
        } catch (AiRateLimited) {
            return ['reply' => "The AI tutor is busy right now, so here is a quick answer from the material instead. Try again in a minute.\n\n".$offline(), 'offline' => true];
        } catch (Throwable $e) {
            report($e);

            return ['reply' => $offline(), 'offline' => true];
        }
    }

    private function offlineLesson(Skill $skill, ?Lesson $lesson, string $mode): string
    {
        $blocks = collect($lesson?->blocks ?? []);
        $callouts = $blocks->where('type', 'callout');
        $pick = fn (string $variant) => $callouts->firstWhere('variant', $variant)['text'] ?? null;

        return match ($mode) {
            'interview' => ($pick('interview') ?? "Interviewers usually ask you to explain {$skill->name} from first principles, then probe trade-offs and failure modes.")
                ."\n\nTry the **Explain it back** box at the end of the lesson for graded feedback.",
            'quiz' => "Try the quick checks in the lesson and the **Practise {$skill->name}** questions, which adapt to your level.",
            default => '**Key idea:** '.($pick('key') ?? $skill->summary)
                ."\n\nThe AI tutor is offline right now, so this is the lesson's own summary. Re-read the section headings in the contents list, then try the explain-it-back check.",
        };
    }

    private function offlineProblem(DsaProblem $problem, string $mode): string
    {
        $hints = $problem->hints ?? [];

        return match ($mode) {
            'hint' => $hints ? '**Hint:** '.$hints[0]."\n\nMore hints are on the Description tab." : 'Think about which data structure from the topics ('.implode(', ', $problem->topics ?? []).') gives you fast lookups.',
            default => 'The AI tutor is offline right now. Use the hints on the Description tab, run the samples, and add your own edge-case tests in the console.',
        };
    }

    /** Plain text of a lesson's blocks, for grounding the model. */
    public static function lessonText(Lesson $lesson): string
    {
        $out = ["# {$lesson->title}"];
        foreach ($lesson->blocks ?? [] as $b) {
            $out[] = match ($b['type']) {
                'heading' => '## '.$b['text'],
                'markdown' => $b['text'],
                'callout' => trim(($b['title'] ?: ucfirst($b['variant'])).': '.$b['text']),
                'code' => "```{$b['language']}\n{$b['code']}\n```",
                'math' => '$$'.$b['tex'].'$$',
                'example' => "Worked example: {$b['problem']}\nSolution: {$b['solution']}",
                'quiz' => "Quick check: {$b['prompt']} Options: ".implode(' | ', $b['options'] ?? []),
                'image' => $b['alt'] ? "[Image: {$b['alt']}]" : '',
                default => '',
            };
        }

        return trim(implode("\n\n", array_filter($out)));
    }
}
