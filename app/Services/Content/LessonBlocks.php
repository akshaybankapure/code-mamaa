<?php

namespace App\Services\Content;

use Illuminate\Support\Str;
use Illuminate\Validation\ValidationException;

/**
 * Lessons are an ordered list of typed blocks stored as JSON. This class defines the block types,
 * cleans and validates what the editor sends, and converts lessons from the original
 * three-field format.
 */
class LessonBlocks
{
    public const MAX_BLOCKS = 200;

    public const CALLOUTS = ['note', 'tip', 'warning', 'interview', 'key'];

    public const CODE_LANGUAGES = ['python', 'javascript', 'typescript', 'sql', 'bash', 'java', 'cpp', 'go', 'json', 'yaml', 'text'];

    /** Field => max length, per block type. */
    private const FIELDS = [
        'heading' => ['text' => 200],
        'markdown' => ['text' => 20000],
        'callout' => ['variant' => 16, 'title' => 200, 'text' => 5000],
        'code' => ['language' => 20, 'code' => 20000, 'caption' => 300],
        'math' => ['tex' => 5000, 'caption' => 300],
        'image' => ['url' => 1000, 'alt' => 300, 'caption' => 300],
        'video' => ['url' => 1000, 'caption' => 300],
        'example' => ['title' => 200, 'problem' => 10000, 'solution' => 10000],
        'quiz' => ['prompt' => 2000, 'explanation' => 3000],
        'divider' => [],
    ];

    public static function types(): array
    {
        return array_keys(self::FIELDS);
    }

    /**
     * Clean editor input into stored blocks. Unknown keys are dropped; bad values raise a
     * validation error naming the block.
     *
     * @param  mixed  $blocks
     */
    public static function clean($blocks, string $field = 'blocks'): array
    {
        if (! is_array($blocks)) {
            throw ValidationException::withMessages([$field => 'Lesson content is not a list of blocks.']);
        }
        if (count($blocks) > self::MAX_BLOCKS) {
            throw ValidationException::withMessages([$field => 'A lesson can have at most '.self::MAX_BLOCKS.' blocks. Split it into two skills.']);
        }

        $clean = [];
        $seen = [];
        foreach (array_values($blocks) as $i => $block) {
            $n = $i + 1;
            $type = is_array($block) ? ($block['type'] ?? null) : null;
            if (! is_string($type) || ! isset(self::FIELDS[$type])) {
                throw ValidationException::withMessages([$field => "Block {$n} has an unknown type."]);
            }

            $id = is_string($block['id'] ?? null) && preg_match('/^[A-Za-z0-9_-]{1,32}$/', $block['id']) ? $block['id'] : Str::random(10);
            while (isset($seen[$id])) {
                $id = Str::random(10);
            }
            $seen[$id] = true;

            $out = ['id' => $id, 'type' => $type];
            foreach (self::FIELDS[$type] as $key => $max) {
                $value = $block[$key] ?? '';
                if (! is_string($value) && ! is_numeric($value)) {
                    $value = '';
                }
                $value = str_replace("\r\n", "\n", (string) $value);
                if (mb_strlen($value) > $max) {
                    throw ValidationException::withMessages([$field => "Block {$n} ({$type}): {$key} is longer than {$max} characters."]);
                }
                $out[$key] = $value;
            }

            $out = self::checkType($out, $n, $field, $block);
            $clean[] = $out;
        }

        return $clean;
    }

    private static function checkType(array $b, int $n, string $field, array $raw): array
    {
        $fail = fn (string $msg) => throw ValidationException::withMessages([$field => "Block {$n} ({$b['type']}): {$msg}"]);

        switch ($b['type']) {
            case 'heading':
                $b['level'] = in_array((int) ($raw['level'] ?? 2), [2, 3], true) ? (int) ($raw['level'] ?? 2) : 2;
                break;
            case 'callout':
                if (! in_array($b['variant'], self::CALLOUTS, true)) {
                    $b['variant'] = 'note';
                }
                break;
            case 'code':
                if (! in_array($b['language'], self::CODE_LANGUAGES, true)) {
                    $b['language'] = 'text';
                }
                break;
            case 'image':
                if ($b['url'] !== '' && ! self::safeImageUrl($b['url'])) {
                    $fail('use an uploaded image or an https:// link.');
                }
                break;
            case 'video':
                if ($b['url'] !== '' && ! VideoEmbed::parse($b['url'])) {
                    $fail('only YouTube, Vimeo and Loom links can be embedded.');
                }
                break;
            case 'quiz':
                // Drop blank options, keeping the marked answer on the same text.
                $rawOptions = is_array($raw['options'] ?? null) ? array_values($raw['options']) : [];
                $marked = (int) ($raw['answer'] ?? 0);
                $options = [];
                $answer = 0;
                foreach ($rawOptions as $i => $o) {
                    $o = is_string($o) ? trim(str_replace("\r\n", "\n", $o)) : '';
                    if ($o === '') {
                        continue;
                    }
                    if (mb_strlen($o) > 500) {
                        $fail('options are limited to 500 characters.');
                    }
                    if ($i === $marked) {
                        $answer = count($options);
                    }
                    $options[] = $o;
                }
                if (count($options) > 6) {
                    $fail('at most 6 options.');
                }
                $b['options'] = $options;
                $b['answer'] = $answer;
                break;
        }

        return $b;
    }

    public static function safeImageUrl(string $url): bool
    {
        return str_starts_with($url, '/content-assets/')
            || (str_starts_with($url, 'https://') && filter_var($url, FILTER_VALIDATE_URL) !== false);
    }

    /** Check a lesson is ready to publish; returns problems learners would notice. */
    public static function publishProblems(array $blocks): array
    {
        $problems = [];
        if ($blocks === []) {
            $problems[] = 'The lesson has no content yet.';
        }
        foreach ($blocks as $i => $b) {
            $n = $i + 1;
            $empty = match ($b['type']) {
                'heading', 'markdown' => trim($b['text']) === '',
                'callout' => trim($b['text']) === '' && trim($b['title']) === '',
                'code' => trim($b['code']) === '',
                'math' => trim($b['tex']) === '',
                'image', 'video' => trim($b['url']) === '',
                'example' => trim($b['problem']) === '',
                'quiz' => trim($b['prompt']) === '' || count($b['options']) < 2,
                default => false,
            };
            if ($empty) {
                $problems[] = "Block {$n} ({$b['type']}) is empty".($b['type'] === 'quiz' ? ' or has fewer than 2 options' : '').'.';
            }
        }

        return $problems;
    }

    /** Rough reading time: 200 words a minute, plus time for code, maths, video and quizzes. */
    public static function estimateMinutes(array $blocks): int
    {
        $words = 0;
        $extra = 0;
        foreach ($blocks as $b) {
            foreach (['text', 'title', 'problem', 'solution', 'prompt', 'explanation', 'caption'] as $k) {
                $words += str_word_count($b[$k] ?? '');
            }
            $extra += match ($b['type']) {
                'code' => 1, 'math' => 0.5, 'video' => 4, 'quiz' => 1, 'example' => 2, default => 0,
            };
        }

        return max(1, (int) round($words / 200 + $extra));
    }

    /** Convert a lesson stored in the original intuition / key points / interview angle format. */
    public static function fromLegacy(string $intuition, array $keyPoints, string $interviewAngle): array
    {
        $blocks = [];
        if (trim($intuition) !== '') {
            $blocks[] = ['id' => Str::random(10), 'type' => 'heading', 'level' => 2, 'text' => 'Intuition'];
            $blocks[] = ['id' => Str::random(10), 'type' => 'markdown', 'text' => trim($intuition)];
        }
        $keyPoints = array_values(array_filter(array_map(fn ($p) => trim((string) $p), $keyPoints)));
        if ($keyPoints) {
            $blocks[] = ['id' => Str::random(10), 'type' => 'heading', 'level' => 2, 'text' => 'Key points'];
            $blocks[] = ['id' => Str::random(10), 'type' => 'markdown', 'text' => implode("\n", array_map(fn ($p) => '- '.$p, $keyPoints))];
        }
        if (trim($interviewAngle) !== '') {
            $blocks[] = ['id' => Str::random(10), 'type' => 'callout', 'variant' => 'interview', 'title' => 'How interviewers ask this', 'text' => trim($interviewAngle)];
        }

        return $blocks;
    }
}
