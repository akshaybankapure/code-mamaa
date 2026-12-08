<?php

namespace App\Services\Library;

use App\Services\Ai\AiClient;
use App\Services\Ai\JsonReply;
use Closure;
use Illuminate\Support\Str;
use RuntimeException;
use Throwable;

/**
 * Drafts one library page with the configured AI provider, then has the model review its own
 * draft as a strict technical reviewer, applies the fixes, and checks structure, length and
 * overlap with existing pages. Pages that still have open issues are saved as "flagged":
 * they build but stay out of search and the sitemap until a person reviews them.
 */
class Generator
{
    private const MAX_TOKENS = 8000;

    /** @var array<string, list<string>> shingles of existing pages, for the duplicate check */
    private array $shingles = [];

    public function __construct(private AiClient $ai, private Library $library, private ?Closure $log = null) {}

    /**
     * @param  array{section: string, slug: string, title: string, track?: string, angle?: string, related?: list<string>}  $topic
     * @param  list<array{title: string, path: string}>  $linkable
     * @return array{page: Page, notes: list<string>}
     */
    public function generate(array $topic, array $linkable): array
    {
        $sectionConfig = $this->library->sections()[$topic['section']] ?? throw new RuntimeException("Unknown section {$topic['section']}");
        $notes = [];

        $messages = Prompts::draft($topic, $sectionConfig, $linkable);
        $reply = $this->ask($messages, 0.5);
        [$description, $body, $problems] = $this->parse($reply, $topic, $sectionConfig);
        if ($problems) {
            $this->say('  structure: '.implode('; ', $problems).' (asking for a rewrite)');
            $reply = $this->ask(Prompts::fixStructure($messages, $reply, $problems), 0.4);
            [$description, $body, $problems] = $this->parse($reply, $topic, $sectionConfig);
        }

        // Up to two review-and-revise rounds; whatever the reviewer still objects to is noted.
        $review = $this->review($topic['title'], $body);
        for ($round = 1; $review !== [] && $round <= 2; $round++) {
            $this->say('  review: '.count($review)." issue(s), revising (round {$round})");
            $reply = $this->ask(Prompts::revise($messages, $reply, $review), 0.3);
            [$description, $body, $problems] = $this->parse($reply, $topic, $sectionConfig);
            $review = $this->review($topic['title'], $body);
        }
        foreach ($review as $issue) {
            $notes[] = 'Reviewer: "'.($issue['quote'] ?? '').'" '.($issue['problem'] ?? '');
        }
        foreach ($problems as $p) {
            $notes[] = 'Structure: '.$p;
        }

        $overlap = $this->overlap($body, "{$topic['section']}/{$topic['slug']}");
        if ($overlap) {
            $notes[] = sprintf('Overlaps %d%% with %s', $overlap['score'], $overlap['key']);
        }

        $page = new Page(
            section: $topic['section'],
            slug: $topic['slug'],
            title: $topic['title'],
            description: $description,
            body: $body,
            track: $topic['track'] ?? null,
            related: $topic['related'] ?? [],
            updated: now()->toDateString(),
            review: $notes ? 'flagged' : 'passed',
        );
        $this->remember($page);

        return ['page' => $page, 'notes' => $notes];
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
        $reply = JsonReply::parse($this->ask(Prompts::topics($section, $sectionConfig, $trackLabel, $count, $existingTitles), 0.7));

        return collect($reply['topics'] ?? [])
            ->filter(fn ($t) => is_array($t) && filled($t['title'] ?? null))
            ->map(fn ($t) => [
                'title' => Str::limit(trim($t['title']), 80, ''),
                'slug' => Str::slug($t['slug'] ?? $t['title']),
                'angle' => trim($t['angle'] ?? ''),
            ])->values()->all();
    }

    /**
     * Split the reply into description and body, and list anything that breaks the brief.
     *
     * @return array{0: string, 1: string, 2: list<string>}
     */
    public function parse(string $reply, array $topic, array $sectionConfig): array
    {
        $reply = trim(preg_replace('/^```(?:markdown|md)?\s*\n|\n```\s*$/', '', trim($reply)));
        $problems = [];
        $description = '';
        $body = $reply;
        if (preg_match('/^DESCRIPTION:\s*(.+?)\n\s*===\s*\n(.*)$/s', $reply, $m)) {
            $description = trim($m[1], " \t\"'");
            $body = trim($m[2]);
        } else {
            $problems[] = 'the reply must start with a DESCRIPTION line followed by a line containing only ===';
        }

        $body = preg_replace('/^#\s+.*\n+/', '', $body); // a stray H1 title
        $page = new Page($topic['section'], $topic['slug'], $topic['title'], $description ?: 'x', $body."\n");

        $len = mb_strlen($description);
        if ($description !== '' && ($len < 90 || $len > 175)) {
            $problems[] = "the description is {$len} characters; it must be 140 to 160";
        }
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

    /** @return list<array{quote?: string, problem?: string, fix?: string}> */
    private function review(string $title, string $body): array
    {
        try {
            $json = JsonReply::parse($this->ask(Prompts::review($title, $body), 0.1, 3000));
        } catch (Throwable $e) {
            return [['quote' => '', 'problem' => 'review step failed: '.$e->getMessage()]];
        }
        if (! $json || ! isset($json['verdict'])) {
            return [['quote' => '', 'problem' => 'review step returned no verdict']];
        }

        return $json['verdict'] === 'pass' ? [] : array_values(array_filter($json['issues'] ?? [], 'is_array'));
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

    private function ask(array $messages, float $temperature, int $maxTokens = self::MAX_TOKENS): string
    {
        $attempt = 0;
        while (true) {
            try {
                $text = trim($this->ai->chat($messages, $temperature, $maxTokens));
                if ($text === '') {
                    throw new RuntimeException('empty reply');
                }

                return $text;
            } catch (Throwable $e) {
                if (++$attempt >= 7) {
                    throw $e;
                }
                // Mostly provider rate limits (429): back off up to two minutes.
                $wait = min(120, 15 * 2 ** ($attempt - 1));
                $this->say("  AI call failed ({$e->getMessage()}); retrying in {$wait}s");
                sleep($wait);
            }
        }
    }

    private function say(string $line): void
    {
        if ($this->log) {
            ($this->log)($line);
        }
    }
}
