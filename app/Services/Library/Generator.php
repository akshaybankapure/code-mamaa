<?php

namespace App\Services\Library;

use App\Services\Ai\JsonReply;
use Closure;
use Illuminate\Support\Str;
use RuntimeException;

/**
 * Writes one library page in two AI calls, which suits rate-limited free plans:
 *  1. draft the page from the section brief;
 *  2. a strict technical review that returns a corrected page when it finds real errors.
 * A third call is spent only when the draft misses the brief's structure. Meta description
 * length is fixed in code. Pages that still break the brief or overlap an existing page are
 * saved as "flagged": they build but stay out of search and the sitemap until a person reviews
 * them. Rate limits never flag a page: QuotaExhausted propagates and the topic stays queued.
 */
class Generator
{
    private const DRAFT_TOKENS = 6000;

    /** @var array<string, array<string, true>> shingles of existing pages, for the duplicate check */
    private array $shingles = [];

    public function __construct(private ThrottledClient $ai, private Library $library, private ?Closure $log = null, private ?string $reviewReasoning = null) {}

    /**
     * @param  array{section: string, slug: string, title: string, track?: string, angle?: string, related?: list<string>}  $topic
     * @param  list<array{title: string, path: string}>  $linkable
     * @return array{page: Page, notes: list<string>, fixed: list<string>}
     */
    public function generate(array $topic, array $linkable): array
    {
        $sectionConfig = $this->library->sections()[$topic['section']] ?? throw new RuntimeException("Unknown section {$topic['section']}");
        $notes = [];

        $messages = Prompts::draft($topic, $sectionConfig, $linkable);
        $reply = $this->ai->chat($messages, 0.5, self::DRAFT_TOKENS);
        [$description, $body, $problems] = $this->parse($reply, $topic, $sectionConfig);
        if ($problems) {
            $this->say('  structure: '.implode('; ', $problems).' (one rewrite)');
            $retry = $this->parse($this->ai->chat(Prompts::fixStructure($messages, $reply, $problems), 0.4, self::DRAFT_TOKENS), $topic, $sectionConfig);
            if (count($retry[2]) <= count($problems)) {
                [$description, $body, $problems] = $retry;
            }
        }

        [$body, $fixed] = $this->reviewAndFix($topic, $sectionConfig, $body);

        foreach ($problems as $p) {
            $notes[] = 'Structure: '.$p;
        }
        foreach ($fixed as $f) {
            if (str_starts_with($f, 'NOT APPLIED: ')) {
                $notes[] = 'Reviewer: '.substr($f, 13);
            }
        }
        $overlap = $this->overlap($body, "{$topic['section']}/{$topic['slug']}");
        if ($overlap) {
            $notes[] = sprintf('Overlaps %d%% with %s', $overlap['score'], $overlap['key']);
        }

        $page = new Page(
            section: $topic['section'],
            slug: $topic['slug'],
            title: $topic['title'],
            description: $description ?: self::fitDescription((new Page('x', 'x', 'x', 'x', $body))->summary()),
            body: $body,
            track: $topic['track'] ?? null,
            related: $topic['related'] ?? [],
            updated: now()->toDateString(),
            review: $notes ? 'flagged' : 'passed',
        );
        $this->remember($page);

        return ['page' => $page, 'notes' => $notes, 'fixed' => $fixed];
    }

    /**
     * Ask for new topics for a section and track.
     *
     * @param  list<string>  $existingTitles
     * @return list<array{title: string, slug: string, angle: string}>
     */
    public function proposeTopics(string $section, string $track, int $count, array $existingTitles): array
    {
        $sectionConfig = $this->library->sections()[$section];
        $trackLabel = config('library.tracks')[$track] ?? $track;
        $reply = JsonReply::parse($this->ai->chat(Prompts::topics($section, $sectionConfig, $trackLabel, $count, $existingTitles), 0.7, 4000));

        return collect($reply['topics'] ?? [])
            ->filter(fn ($t) => is_array($t) && filled($t['title'] ?? null))
            ->map(fn ($t) => [
                'title' => Str::limit(trim($t['title']), 80, ''),
                'slug' => Str::slug($t['slug'] ?? $t['title']),
                'angle' => trim($t['angle'] ?? ''),
            ])->values()->all();
    }

    /**
     * Split the reply into description and body, fix the description length in code, and list
     * anything that breaks the brief.
     *
     * @return array{0: string, 1: string, 2: list<string>}
     */
    public function parse(string $reply, array $topic, array $sectionConfig): array
    {
        $reply = trim(preg_replace('/^```(?:markdown|md)?\s*\n|\n```\s*$/', '', trim($reply)));
        $problems = [];
        $description = '';
        $body = $reply;
        if (preg_match('/^DESCRIPTION:\s*(.+?)\n\s*===\s*\n(.*)$/s', $reply, $m)
            || preg_match('/^DESCRIPTION:\s*(.+?)\n(.*)$/s', $reply, $m)) {
            // A missing === separator is tolerated: not worth an AI call.
            $description = self::fitDescription(trim($m[1], " \t\"'"));
            $body = trim($m[2]);
        }

        $body = preg_replace('/^#\s+.*\n+/', '', $body); // a stray H1 title
        $page = new Page($topic['section'], $topic['slug'], $topic['title'], $description ?: 'x', $body."\n");

        $words = $page->wordCount();
        if ($words < $sectionConfig['min_words']) {
            $problems[] = "the body is only {$words} words; it must be at least {$sectionConfig['min_words']}";
        }
        if (preg_match_all('/^## /m', $body) < 3) {
            $problems[] = 'use the ## section headings from the brief';
        }
        [$minFaq] = $sectionConfig['faqs'];
        $faqCount = count($page->faqs());
        if ($minFaq > 0 && $faqCount < $minFaq) {
            $problems[] = "the FAQ/questions section has {$faqCount} ### questions; it needs at least {$minFaq}";
        }
        if (preg_match('/^## .{60,}$/m', $body)) {
            $problems[] = 'keep ## headings short: write only the quoted heading text from the brief, not the guidance after it';
        }
        if (preg_match('/\$\$|\\\\(frac|sum|mathbb|begin)\b/', $body)) {
            $problems[] = 'LaTeX found; write formulas as plain text or inline code';
        }
        if (preg_match('/\b(as an ai|in this article|in conclusion|lorem ipsum|TODO)\b/i', $body)) {
            $problems[] = 'remove filler phrases such as "In this article" or "In conclusion"';
        }

        return [$description, trim($body), $problems];
    }

    /** Trim a meta description to at most 160 characters at a sentence or word boundary. */
    public static function fitDescription(string $text): string
    {
        $text = trim(preg_replace('/\s+/', ' ', $text));
        if (mb_strlen($text) <= 160) {
            return $text;
        }
        $cut = mb_substr($text, 0, 160);
        $sentence = mb_strrpos($cut, '. ');
        if ($sentence !== false && $sentence >= 100) {
            return mb_substr($cut, 0, $sentence + 1);
        }

        return rtrim(mb_substr($cut, 0, (int) mb_strrpos(mb_substr($cut, 0, 157), ' ')), ' ,;:-').'...';
    }

    /**
     * One review call. Returns the (possibly corrected) body and the issues it fixed. A corrected
     * page that breaks the brief or loses much of its length is rejected in favour of the draft,
     * and its issues come back marked "NOT APPLIED" so the page gets flagged.
     *
     * @return array{0: string, 1: list<string>}
     */
    private function reviewAndFix(array $topic, array $sectionConfig, string $body): array
    {
        $reply = trim($this->ai->chat(Prompts::reviewAndFix($topic['title'], $body), 0.1, self::DRAFT_TOKENS + 2000, $this->reviewReasoning));
        // Some models think out loud before answering: read from the last VERDICT line on.
        if (preg_match_all('/^VERDICT:/mi', $reply, $all, PREG_OFFSET_CAPTURE) && $all[0]) {
            $reply = substr($reply, end($all[0])[1]);
        }
        if (preg_match('/^VERDICT:\s*pass\b/i', $reply)) {
            return [$body, []];
        }
        if (! preg_match('/^VERDICT:\s*fixed\s*\n\s*ISSUES:\s*\n(.*?)\n\s*===\s*\n(.*)$/is', $reply, $m)) {
            $this->say('  review reply was not in the expected format; keeping the draft');

            return [$body, ['NOT APPLIED: the review step could not be read; check this page by hand']];
        }
        $issues = array_values(array_filter(array_map(fn ($l) => trim(ltrim(trim($l), '-* ')), explode("\n", $m[1]))));
        [, $fixedBody, $problems] = $this->parse("DESCRIPTION: x\n===\n".trim($m[2]), $topic, $sectionConfig);
        if ($problems || mb_strlen(Page::plain($fixedBody)) < 0.85 * mb_strlen(Page::plain($body))) {
            $this->say('  the corrected page lost content; keeping the draft and flagging the issues');

            return [$body, array_map(fn ($i) => 'NOT APPLIED: '.$i, $issues)];
        }
        $this->say('  review fixed '.count($issues).' issue(s)');

        return [$fixedBody, $issues];
    }

    /** Highest 5-word-shingle overlap with an existing page, if it is high enough to matter. */
    public function overlap(string $body, string $key): ?array
    {
        if ($this->shingles === []) {
            foreach ($this->library->filePages() as $page) {
                $this->shingles[$page->key()] = $this->shinglesOf($page->body);
            }
        }
        $mine = $this->shinglesOf($body);
        $best = null;
        foreach ($this->shingles as $other => $theirs) {
            if ($other === $key || ! $mine || ! $theirs) {
                continue;
            }
            $score = (int) round(100 * count(array_intersect_key($mine, $theirs)) / min(count($mine), count($theirs)));
            if ($score >= 25 && (! $best || $score > $best['score'])) {
                $best = ['key' => $other, 'score' => $score];
            }
        }

        return $best;
    }

    private function remember(Page $page): void
    {
        if ($this->shingles !== []) {
            $this->shingles[$page->key()] = $this->shinglesOf($page->body);
        }
    }

    /** @return array<string, true> */
    private function shinglesOf(string $markdown): array
    {
        $words = preg_split('/\W+/u', mb_strtolower(Page::plain($markdown)), -1, PREG_SPLIT_NO_EMPTY);
        $set = [];
        for ($i = 0; $i + 5 <= count($words); $i++) {
            $set[implode(' ', array_slice($words, $i, 5))] = true;
        }

        return $set;
    }

    private function say(string $line): void
    {
        if ($this->log) {
            ($this->log)($line);
        }
    }
}
