<?php

namespace App\Console\Commands;

use App\Services\Ai\OpenAiCompatibleClient;
use App\Services\Library\Generator;
use App\Services\Library\Library;
use Illuminate\Console\Command;
use Throwable;

/**
 * Writes library pages for topics in content/library/topics.json that have no markdown file yet.
 * Run it on a developer machine (or CI) with AI_* set, review the diff, and commit the files.
 * It never touches the database and never runs on the live server.
 */
class GenerateLibrary extends Command
{
    protected $signature = 'library:generate
        {--section= : Only this section}
        {--track= : Only this track}
        {--only= : Comma-separated slugs to generate}
        {--limit=10 : Most pages to write in this run}
        {--force : Regenerate pages that already have a file}
        {--model= : Use this model instead of AI_MODEL (a larger model gives more accurate pages)}
        {--quiet-on-quota : Exit successfully when stopped by the provider rate limit, for scheduled runs}
        {--pause=8 : Seconds to wait between pages, to stay under provider rate limits}';

    protected $description = 'Generate free library pages from the topic list with the configured AI provider';

    public function handle(Library $library): int
    {
        $client = $this->client();
        if (! $client->enabled()) {
            $this->error('Set AI_BASE_URL, AI_API_KEY and AI_MODEL in .env first.');

            return self::FAILURE;
        }

        $topics = $this->topics();
        $only = array_filter(array_map('trim', explode(',', (string) $this->option('only'))));
        $todo = collect($topics)
            ->when($this->option('section'), fn ($c, $s) => $c->where('section', $s))
            ->when($this->option('track'), fn ($c, $t) => $c->where('track', $t))
            ->when($only, fn ($c) => $c->whereIn('slug', $only))
            ->filter(fn ($t) => $this->option('force') || ! $library->fileExists($t['section'], $t['slug']))
            ->take((int) $this->option('limit'))
            ->values();

        if ($todo->isEmpty()) {
            $this->info('Nothing to generate.');

            return self::SUCCESS;
        }

        $generator = new Generator($client, $library, fn ($line) => $this->line($line));
        $written = $flagged = $failed = 0;
        foreach ($todo as $i => $topic) {
            $this->info(sprintf('[%d/%d] %s/%s', $i + 1, $todo->count(), $topic['section'], $topic['slug']));
            try {
                ['page' => $page, 'notes' => $notes] = $generator->generate($topic, $this->linkable($topics, $topic));
            } catch (Throwable $e) {
                $this->error('  failed: '.$e->getMessage());
                $failed++;
                if (str_contains($e->getMessage(), '429')) {
                    // Still rate limited after long backoff: most likely the provider's daily
                    // token quota. Stop here; the next run carries on where this one left off.
                    $this->warn('  The AI provider is still rate limiting. Stopping; run again later to continue.');
                    break;
                }

                continue;
            }
            $library->writeFile($page);
            $written++;
            if ($notes) {
                $flagged++;
                $this->warn('  flagged for human review (kept out of search until fixed):');
                foreach ($notes as $n) {
                    $this->warn('   - '.$n);
                }
            } else {
                $this->line(sprintf('  ok: %d words, %d FAQs', $page->wordCount(), count($page->faqs())));
            }
            if ($i < $todo->count() - 1) {
                sleep((int) $this->option('pause'));
            }
        }

        $this->info("Wrote {$written} page(s), {$flagged} flagged. Review them, set `review: passed` on fixed ones, then commit.");

        return $failed > 0 && $written === 0 && ! $this->option('quiet-on-quota') ? self::FAILURE : self::SUCCESS;
    }

    private function client(): OpenAiCompatibleClient
    {
        return new OpenAiCompatibleClient(
            config('ai.base_url'),
            config('ai.api_key'),
            $this->option('model') ?: config('ai.model'),
            600,
            [
                'top_p' => config('ai.top_p'),
                'reasoning_effort' => config('ai.reasoning_effort'),
                'stream' => config('ai.stream'),
            ],
        );
    }

    /** @return list<array<string, mixed>> */
    private function topics(): array
    {
        $path = config('library.topics');

        return is_file($path) ? json_decode(file_get_contents($path), true) ?? [] : [];
    }

    /** Pages the draft may link to: same track first, then the rest. */
    private function linkable(array $topics, array $topic): array
    {
        return collect($topics)
            ->reject(fn ($t) => $t['section'] === $topic['section'] && $t['slug'] === $topic['slug'])
            ->sortBy(fn ($t) => ($t['track'] ?? null) === ($topic['track'] ?? null) ? 0 : 1)
            ->map(fn ($t) => ['title' => $t['title'], 'path' => '/'.config('library.path')."/{$t['section']}/{$t['slug']}/"])
            ->values()->all();
    }
}
