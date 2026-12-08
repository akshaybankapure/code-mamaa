<?php

namespace App\Services\Content;

/**
 * Converts between lesson blocks and a plain Markdown dialect, so a model can write (and
 * revise) a whole lesson as text instead of hand-built JSON.
 *
 *   ## Section / ### Subsection    -> heading blocks
 *   paragraphs, lists, tables      -> text blocks
 *   ```python ... ```              -> code blocks
 *   $$ ... $$ on their own lines   -> formula blocks
 *   > [!TIP] Title  + "> " lines   -> callouts (NOTE, TIP, WARNING, KEY, INTERVIEW)
 *   :::example Title ... --- ... ::: -> worked example (problem, then solution)
 *   :::quiz  Q: ... / - [ ] / - [x] / Explanation: ... ::: -> quick check
 *   ---                            -> divider
 */
class LessonMarkdown
{
    /** @return array<int, array<string, mixed>> raw blocks, to be passed through LessonBlocks::clean() */
    public static function toBlocks(string $markdown): array
    {
        $lines = explode("\n", str_replace("\r\n", "\n", trim($markdown)));
        $blocks = [];
        $text = [];
        $flush = function () use (&$text, &$blocks) {
            $body = trim(implode("\n", $text));
            if ($body !== '') {
                $blocks[] = ['type' => 'markdown', 'text' => $body];
            }
            $text = [];
        };

        for ($i = 0, $n = count($lines); $i < $n; $i++) {
            $line = $lines[$i];
            $trim = trim($line);

            if (preg_match('/^(#{1,3})\s+(.+)$/', $trim, $m)) {
                $flush();
                $blocks[] = ['type' => 'heading', 'level' => strlen($m[1]) === 3 ? 3 : 2, 'text' => trim($m[2], ' #')];

                continue;
            }

            if (preg_match('/^```\s*([\w+#-]*)\s*$/', $trim, $m)) {
                $flush();
                $code = [];
                for ($i++; $i < $n && ! preg_match('/^```\s*$/', trim($lines[$i])); $i++) {
                    $code[] = $lines[$i];
                }
                $blocks[] = ['type' => 'code', 'language' => self::language($m[1]), 'code' => rtrim(implode("\n", $code)), 'caption' => ''];

                continue;
            }

            if (str_starts_with($trim, '$$')) {
                $flush();
                $tex = [substr($trim, 2)];
                if (! (strlen($trim) > 2 && str_ends_with($trim, '$$'))) {
                    for ($i++; $i < $n; $i++) {
                        $tex[] = $lines[$i];
                        if (str_ends_with(trim($lines[$i]), '$$')) {
                            break;
                        }
                    }
                }
                $tex = trim(preg_replace('/\$\$\s*$/', '', implode("\n", $tex)));
                if ($tex !== '') {
                    $blocks[] = ['type' => 'math', 'tex' => $tex, 'caption' => ''];
                }

                continue;
            }

            if (preg_match('/^>\s*\[!(\w+)\]\s*(.*)$/', $trim, $m)) {
                $flush();
                $body = [];
                for ($i++; $i < $n && str_starts_with(ltrim($lines[$i]), '>'); $i++) {
                    $body[] = preg_replace('/^\s*>\s?/', '', $lines[$i]);
                }
                $i--;
                $variant = strtolower($m[1]);
                $blocks[] = [
                    'type' => 'callout',
                    'variant' => in_array($variant, LessonBlocks::CALLOUTS, true) ? $variant : ($variant === 'important' ? 'key' : ($variant === 'caution' ? 'warning' : 'note')),
                    'title' => trim($m[2]),
                    'text' => trim(implode("\n", $body)),
                ];

                continue;
            }

            if (preg_match('/^:::\s*(example|quiz)\b\s*(.*)$/i', $trim, $m)) {
                $flush();
                $body = [];
                for ($i++; $i < $n && trim($lines[$i]) !== ':::'; $i++) {
                    $body[] = $lines[$i];
                }
                $blocks[] = strtolower($m[1]) === 'example'
                    ? self::example(trim($m[2]), $body)
                    : self::quiz($body);

                continue;
            }

            if (preg_match('/^(-{3,}|\*{3,})$/', $trim) && trim(implode('', $text)) === '') {
                $flush();
                $blocks[] = ['type' => 'divider'];

                continue;
            }

            $text[] = $line;
        }
        $flush();

        return array_values(array_filter($blocks, fn ($b) => $b !== null));
    }

    /** Blocks back to the same dialect (used to hand a draft to a reviewer model). */
    public static function fromBlocks(array $blocks): string
    {
        $out = [];
        foreach ($blocks as $b) {
            $out[] = match ($b['type']) {
                'heading' => str_repeat('#', ($b['level'] ?? 2) === 3 ? 3 : 2).' '.$b['text'],
                'markdown' => $b['text'],
                'code' => "```{$b['language']}\n{$b['code']}\n```",
                'math' => "$$\n{$b['tex']}\n$$",
                'callout' => '> [!'.strtoupper($b['variant']).']'.($b['title'] !== '' ? ' '.$b['title'] : '')."\n"
                    .implode("\n", array_map(fn ($l) => '> '.$l, explode("\n", $b['text']))),
                'example' => ":::example {$b['title']}\n{$b['problem']}\n---\n{$b['solution']}\n:::",
                'quiz' => ":::quiz\nQ: {$b['prompt']}\n"
                    .implode("\n", array_map(fn ($o, $k) => '- ['.($k === $b['answer'] ? 'x' : ' ').'] '.$o, $b['options'], array_keys($b['options'])))
                    .($b['explanation'] !== '' ? "\nExplanation: {$b['explanation']}" : '')."\n:::",
                'image' => "![{$b['alt']}]({$b['url']})",
                'video' => "Video: {$b['url']}",
                default => '---',
            };
        }

        return implode("\n\n", $out);
    }

    private static function example(string $title, array $body): array
    {
        $problem = [];
        $solution = [];
        $inSolution = false;
        foreach ($body as $l) {
            if (! $inSolution && preg_match('/^-{3,}\s*$/', trim($l))) {
                $inSolution = true;

                continue;
            }
            if ($inSolution) {
                $solution[] = $l;
            } else {
                $problem[] = $l;
            }
        }

        return ['type' => 'example', 'title' => $title, 'problem' => trim(implode("\n", $problem)), 'solution' => trim(implode("\n", $solution))];
    }

    private static function quiz(array $body): array
    {
        $prompt = [];
        $options = [];
        $answer = 0;
        $explanation = [];
        $section = 'prompt';
        foreach ($body as $l) {
            $t = trim($l);
            if (preg_match('/^[-*]\s*\[( |x|X)\]\s*(.+)$/', $t, $m)) {
                if (strtolower($m[1]) === 'x') {
                    $answer = count($options);
                }
                $options[] = trim($m[2]);
                $section = 'options';
            } elseif (preg_match('/^(explanation|why)\s*:\s*(.*)$/i', $t, $m)) {
                $explanation[] = $m[2];
                $section = 'explanation';
            } elseif ($section === 'explanation') {
                $explanation[] = $l;
            } elseif ($section === 'prompt') {
                $prompt[] = preg_replace('/^(Q|Question)\s*:\s*/i', '', $l);
            }
        }

        return ['type' => 'quiz', 'prompt' => trim(implode("\n", $prompt)), 'options' => $options, 'answer' => $answer, 'explanation' => trim(implode("\n", $explanation))];
    }

    private static function language(string $lang): string
    {
        $lang = strtolower($lang);
        $alias = ['py' => 'python', 'js' => 'javascript', 'ts' => 'typescript', 'sh' => 'bash', 'shell' => 'bash', 'c++' => 'cpp', 'yml' => 'yaml', '' => 'text'];
        $lang = $alias[$lang] ?? $lang;

        return in_array($lang, LessonBlocks::CODE_LANGUAGES, true) ? $lang : 'text';
    }
}
