<?php

namespace App\Console\Commands;

use App\Services\Library\Generator;
use App\Services\Library\Library;
use App\Services\Library\QuotaExhausted;
use App\Services\Library\ThrottledClient;
use Illuminate\Console\Command;
use Illuminate\Support\Str;

/**
 * Asks the AI provider for new topics and appends the distinct ones to content/library/topics.json.
 * With --fill it tops every section and track up to the counts in config('library.plan').
 * Review and prune the list before (or while) pages are generated.
 */
class ProposeLibraryTopics extends Command
{
    protected $signature = 'library:topics
        {section? : Section key, e.g. concepts}
        {track? : Track key, e.g. deep-learning}
        {--count=20 : How many topics to ask for}
        {--fill : Top every section and track up to the planned counts in config/library.php}
        {--model= : Use this model instead of AI_MODEL}
        {--reasoning= : reasoning_effort to send (empty uses AI_REASONING_EFFORT)}';

    protected $description = 'Propose new library topics and add them to topics.json';

    public function handle(Library $library): int
    {
        $ai = ThrottledClient::fromConfig($this->option('model') ?: null, $this->option('reasoning') ?: null);
        $ai->log = fn ($line) => $this->line($line);
        if (! $ai->enabled()) {
            $this->error('Set AI_BASE_URL, AI_API_KEY and AI_MODEL in .env first.');

            return self::FAILURE;
        }
        $generator = new Generator($ai, $library);

        if ($this->option('fill')) {
            try {
                foreach (config('library.plan') as $section => $tracks) {
                    foreach ($tracks as $track => $target) {
                        $have = collect($this->load())->where('section', $section)->where('track', $track)->count();
                        if ($have < $target) {
                            $this->line("{$section} / {$track}: {$have} of {$target}");
                            $this->propose($generator, $library, $section, $track, min(25, $target - $have + 3), $target - $have);
                        }
                    }
                }
            } catch (QuotaExhausted $e) {
                $this->warn($e->getMessage().' The next run carries on.');
            }
            $this->info(count($this->load()).' topics planned in total.');

            return self::SUCCESS;
        }

        $section = (string) $this->argument('section');
        $track = (string) $this->argument('track');
        if (! isset($library->sections()[$section]) || ! isset(config('library.tracks')[$track])) {
            $this->error('Give a section and track (see config/library.php), or use --fill.');

            return self::FAILURE;
        }
        $count = (int) $this->option('count');
        $this->propose($generator, $library, $section, $track, $count, $count);

        return self::SUCCESS;
    }

    private function propose(Generator $generator, Library $library, string $section, string $track, int $ask, int $keep): void
    {
        $topics = $this->load();
        $existing = collect($topics)->where('section', $section);
        $seen = collect($topics)->map(fn ($t) => $t['section'].'|'.$this->norm($t['title']))->all();
        $slugs = collect($topics)->map(fn ($t) => $t['section'].'/'.$t['slug'])->all();

        $added = 0;
        foreach ($generator->proposeTopics($section, $track, $ask, $existing->pluck('title')->all()) as $t) {
            $norm = $section.'|'.$this->norm($t['title']);
            if ($added >= $keep || $t['slug'] === '' || in_array("{$section}/{$t['slug']}", $slugs, true) || in_array($norm, $seen, true)) {
                continue;
            }
            $topics[] = ['section' => $section, 'track' => $track, 'slug' => Str::limit($t['slug'], 60, ''), 'title' => $t['title'], 'angle' => $t['angle']];
            $slugs[] = "{$section}/{$t['slug']}";
            $seen[] = $norm;
            $added++;
            $this->line("+ {$t['title']} ({$t['slug']})");
        }

        file_put_contents(config('library.topics'), json_encode($topics, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE)."\n");
        $this->info("Added {$added} topic(s) to {$section} / {$track}.");
    }

    /** @return list<array<string, mixed>> */
    private function load(): array
    {
        $path = config('library.topics');

        return is_file($path) ? json_decode(file_get_contents($path), true) ?? [] : [];
    }

    /** Title reduced to its sorted keywords, so reworded duplicates are caught. */
    private function norm(string $title): string
    {
        $stop = ['the', 'a', 'an', 'and', 'or', 'of', 'in', 'for', 'to', 'explained', 'interview', 'questions', 'answers', 'guide', 'what', 'is', 'how', 'vs', 'cheat', 'sheet', 'pattern'];
        $words = array_diff(explode('-', Str::slug($title)), $stop);
        sort($words);

        return implode(' ', $words);
    }
}
