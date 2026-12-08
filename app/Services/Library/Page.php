<?php

namespace App\Services\Library;

use Illuminate\Support\Str;
use InvalidArgumentException;

/**
 * One library page, whether it came from a markdown file in the repo or an admin row.
 *
 * The markdown format is a small front matter block of "key: value" lines, then the body:
 *
 *     ---
 *     title: Attention mechanism explained
 *     description: One or two sentences for search results.
 *     track: deep-learning
 *     related: concepts/transformer, compare/rnn-vs-transformer
 *     updated: 2026-12-08
 *     review: passed
 *     ---
 *     First paragraph is the summary.
 *
 *     ## A section
 *     ...
 *     ## Frequently asked questions
 *     ### A question?
 *     The answer.
 */
class Page
{
    /** Headings whose "### question" children become FAQPage structured data. */
    public const FAQ_HEADINGS = ['frequently asked questions', 'interview questions and answers'];

    /**
     * @param  list<string>  $related  "section/slug" references
     */
    public function __construct(
        public string $section,
        public string $slug,
        public string $title,
        public string $description,
        public string $body,
        public ?string $track = null,
        public array $related = [],
        public ?string $updated = null,
        public string $review = 'passed',
        public string $origin = 'file',
    ) {}

    public static function fromMarkdown(string $section, string $slug, string $text, string $origin = 'file'): self
    {
        $text = str_replace("\r\n", "\n", $text);
        if (! preg_match('/\A---\n(.*?)\n---\n(.*)\z/s', $text, $m)) {
            throw new InvalidArgumentException("{$section}/{$slug}: missing front matter");
        }
        $meta = [];
        foreach (explode("\n", $m[1]) as $line) {
            if (preg_match('/^([a-z_]+):\s*(.*)$/', trim($line), $kv)) {
                $meta[$kv[1]] = trim($kv[2]);
            }
        }
        foreach (['title', 'description'] as $required) {
            if (($meta[$required] ?? '') === '') {
                throw new InvalidArgumentException("{$section}/{$slug}: missing {$required}");
            }
        }

        return new self(
            section: $section,
            slug: $slug,
            title: $meta['title'],
            description: $meta['description'],
            body: trim($m[2])."\n",
            track: ($meta['track'] ?? '') ?: null,
            related: array_values(array_filter(array_map('trim', explode(',', $meta['related'] ?? '')))),
            updated: ($meta['updated'] ?? '') ?: null,
            review: ($meta['review'] ?? '') ?: 'passed',
            origin: $origin,
        );
    }

    public function toMarkdown(): string
    {
        $meta = array_filter([
            'title' => $this->title,
            'description' => $this->description,
            'track' => $this->track,
            'related' => implode(', ', $this->related),
            'updated' => $this->updated,
            'review' => $this->review,
        ], fn ($v) => $v !== null && $v !== '');
        $front = collect($meta)->map(fn ($v, $k) => $k.': '.str_replace("\n", ' ', $v))->implode("\n");

        return "---\n{$front}\n---\n".trim($this->body)."\n";
    }

    public function key(): string
    {
        return $this->section.'/'.$this->slug;
    }

    /** Pages a reviewer flagged stay reachable but are kept out of search and the sitemap. */
    public function indexable(): bool
    {
        return $this->review !== 'flagged';
    }

    /** First paragraph of the body, as plain text. */
    public function summary(): string
    {
        foreach (preg_split('/\n\s*\n/', trim($this->body)) as $block) {
            $block = trim($block);
            if ($block !== '' && ! preg_match('/^(#|```|\||[-*] |\d+\. |>)/', $block)) {
                return self::plain($block);
            }
        }

        return $this->description;
    }

    public function wordCount(): int
    {
        return str_word_count(self::plain($this->body));
    }

    /**
     * Questions and answers under the FAQ heading, as plain markdown answers.
     *
     * @return list<array{q: string, a: string}>
     */
    public function faqs(): array
    {
        $faqs = [];
        $inFaq = false;
        $current = null;
        foreach (explode("\n", $this->body) as $line) {
            if (preg_match('/^## (.+)$/', $line, $h)) {
                $inFaq = in_array(Str::lower(trim($h[1])), self::FAQ_HEADINGS, true);
                $current = null;

                continue;
            }
            if (! $inFaq) {
                continue;
            }
            if (preg_match('/^### (.+)$/', $line, $q)) {
                $faqs[] = ['q' => trim($q[1]), 'a' => ''];
                $current = array_key_last($faqs);
            } elseif ($current !== null) {
                $faqs[$current]['a'] .= $line."\n";
            }
        }

        return array_values(array_filter(
            array_map(fn ($f) => ['q' => $f['q'], 'a' => trim($f['a'])], $faqs),
            fn ($f) => $f['a'] !== '',
        ));
    }

    /** Markdown to plain text, good enough for word counts, summaries and JSON-LD. */
    public static function plain(string $markdown): string
    {
        $text = preg_replace('/```.*?```/s', ' ', $markdown);
        $text = preg_replace('/!\[[^\]]*\]\([^)]*\)/', ' ', $text);
        $text = preg_replace('/\[([^\]]+)\]\([^)]*\)/', '$1', $text);
        $text = preg_replace('/[`*_>#|]/', '', $text);
        $text = preg_replace('/^\s*[-+]\s+/m', '', $text);

        return trim(preg_replace('/\s+/', ' ', $text));
    }
}
