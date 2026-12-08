<?php

namespace App\Console\Commands;

use App\Services\Library\Generator;
use App\Services\Library\Library;
use App\Services\Library\QuotaExhausted;
use App\Services\Library\ThrottledClient;
use Illuminate\Console\Command;
use Throwable;

/**
 * Writes library pages for topics in content/library/topics.json that have no markdown file yet.
 * Run it on a developer machine or in CI with AI_* set, review the diff, and commit the files.
 * It never touches the database and never runs on the live server.
 *
 * Built for free, rate-limited AI plans: calls are paced from the provider's rate-limit headers,
 * each page costs two calls, and when the quota runs out the run stops and leaves the rest
 * queued. Running it again carries on where it stopped.
 */
class GenerateLibrary extends Command
{
    protected $signature = 'library:generate
        {--section= : Only these sections (comma-separated)}
        {--except= : Skip these sections (comma-separated)}
        {--track= : Only this track}
        {--only= : Comma-separated slugs to generate}
        {--limit=10 : Most pages to write in this run}
        {--max-minutes=150 : Stop starting new pages after this many minutes}
        {--token-budget=0 : Stop starting new pages once this many tokens are used (0 = no cap); keeps quota free for the live app}
        {--force : Regenerate pages that already have a file}
        {--model= : Use this model instead of AI_MODEL}
        {--reasoning= : reasoning_effort to send (empty uses AI_REASONING_EFFORT; "none" saves tokens on models that support it)}
        {--review-reasoning= : reasoning_effort for the review step only (e.g. medium, for more careful fact checks)}
        {--quiet-on-quota : Exit successfully when stopped by the provider rate limit, for scheduled runs}';

    protected $description = 'Generate free library pages from the topic list with the configured AI provider';

    public function handle(Library $library): int
    {
        $client = ThrottledClient::fromConfig($this->option('model') ?: null, $this->option('reasoning') ?: null);
        if (! $client->enabled()) {
            $this->error('Set AI_BASE_URL, AI_API_KEY and AI_MODEL in .env first.');

            return self::FAILURE;
        }
        $client->log = fn ($line) => $this->line($line);

        $topics = $this->topics();
        $only = array_filter(array_map('trim', explode(',', (string) $this->option('only'))));
        $queue = collect($topics)
            ->when($this->option('section'), fn ($c, $s) => $c->whereIn('section', explode(',', $s)))
            ->when($this->option('except'), fn ($c, $s) => $c->whereNotIn('section', explode(',', $s)))
            ->when($this->option('track'), fn ($c, $t) => $c->where('track', $t))
            ->when($only, fn ($c) => $c->whereIn('slug', $only))
            ->filter(fn ($t) => $this->option('force') || ! $library->fileExists($t['section'], $t['slug']))
            ->values();
        $todo = $queue->take((int) $this->option('limit'));

        if ($todo->isEmpty()) {
            $this->info('Nothing to generate: every topic has a page.');

            return self::SUCCESS;
        }
        $this->info("{$queue->count()} topic(s) without a page; writing up to {$todo->count()} with {$client->model()}.");

        $generator = new Generator($client, $library, fn ($line) => $this->line($line), $this->option('review-reasoning') ?: null);
        $started = microtime(true);
        $deadline = $started + 60 * (int) $this->option('max-minutes');
        $written = $flagged = $failed = 0;
        $stoppedByQuota = false;

        foreach ($todo as $i => $topic) {
            $budget = (int) $this->option('token-budget');
            if ($budget > 0 && $client->tokensUsed + 10000 > $budget) {
                $this->warn("Token budget of {$budget} reached; the remaining topics stay queued.");
                break;
            }
            if (microtime(true) > $deadline) {
                $this->warn('Time budget used up; the remaining topics stay queued.');
                break;
            }
            $this->info(sprintf('[%d/%d] %s/%s', $i + 1, $todo->count(), $topic['section'], $topic['slug']));
            $pageStart = microtime(true);
            $tokensBefore = $client->tokensUsed;
            try {
                ['page' => $page, 'notes' => $notes, 'fixed' => $fixed] = $generator->generate($topic, $this->linkable($topics, $topic));
            } catch (QuotaExhausted $e) {
                $this->warn('  '.$e->getMessage().' Stopping; this topic and the rest stay queued for the next run.');
                $stoppedByQuota = true;
                break;
            } catch (Throwable $e) {
                $this->error('  failed: '.$e->getMessage().' (left queued)');
                $failed++;

                continue;
            }
            $library->writeFile($page);
            $written++;
            foreach ($fixed as $f) {
                if (! str_starts_with($f, 'NOT APPLIED')) {
                    $this->line('  corrected: '.mb_substr($f, 0, 200));
                }
            }
            $stats = sprintf('%d words, %d FAQs, %s tokens, %ds', $page->wordCount(), count($page->faqs()),
                number_format($client->tokensUsed - $tokensBefore), microtime(true) - $pageStart);
            if ($notes) {
                $flagged++;
                $this->warn("  flagged for human review ({$stats}); kept out of search until fixed:");
                foreach ($notes as $n) {
                    $this->warn('   - '.mb_substr($n, 0, 300));
                }
            } else {
                $this->line("  ok: {$stats}");
            }
        }

        $minutes = max(1 / 60, (microtime(true) - $started) / 60);
        $this->newLine();
        $this->info(sprintf(
            'Wrote %d page(s) (%d flagged, %d failed) in %.1f min: %.1f pages/hour, %s tokens (%s per page), %d AI calls. %d topic(s) still queued.',
            $written, $flagged, $failed, $minutes, $written / $minutes * 60,
            number_format($client->tokensUsed), $written ? number_format($client->tokensUsed / $written) : '0', $client->calls,
            $queue->count() - $written,
        ));

        if ($stoppedByQuota && ! $this->option('quiet-on-quota') && $written === 0) {
            return self::FAILURE;
        }

        return $failed > 0 && $written === 0 ? self::FAILURE : self::SUCCESS;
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
