<?php

namespace App\Console\Commands;

use App\Services\Library\Generator;
use App\Services\Library\Library;
use App\Services\Library\ThrottledClient;
use Illuminate\Console\Command;
use Illuminate\Support\Str;

/**
 * Asks the AI provider for new topics and appends the distinct ones to content/library/topics.json.
 * Review and prune the list before running library:generate.
 */
class ProposeLibraryTopics extends Command
{
    protected $signature = 'library:topics
        {section : Section key, e.g. concepts}
        {track : Track key, e.g. deep-learning}
        {--count=20 : How many topics to ask for}';

    protected $description = 'Propose new library topics for a section and track and add them to topics.json';

    public function handle(Library $library): int
    {
        $section = $this->argument('section');
        $track = $this->argument('track');
        if (! isset($library->sections()[$section]) || ! isset(config('library.tracks')[$track])) {
            $this->error('Unknown section or track. See config/library.php.');

            return self::FAILURE;
        }
        $ai = ThrottledClient::fromConfig();
        $ai->log = fn ($line) => $this->line($line);
        if (! $ai->enabled()) {
            $this->error('Set AI_BASE_URL, AI_API_KEY and AI_MODEL in .env first.');

            return self::FAILURE;
        }

        $path = config('library.topics');
        $topics = is_file($path) ? json_decode(file_get_contents($path), true) ?? [] : [];
        $existing = collect($topics)->where('section', $section);
        $seen = $existing->map(fn ($t) => $this->norm($t['title']))->all();
        $slugs = collect($topics)->map(fn ($t) => $t['section'].'/'.$t['slug'])->all();

        $proposed = (new Generator($ai, $library))->proposeTopics($section, $track, (int) $this->option('count'), $existing->pluck('title')->all());
        $added = 0;
        foreach ($proposed as $t) {
            $norm = $this->norm($t['title']);
            if (in_array("{$section}/{$t['slug']}", $slugs, true) || in_array($norm, $seen, true)) {
                continue;
            }
            $topics[] = ['section' => $section, 'track' => $track, 'slug' => $t['slug'], 'title' => $t['title'], 'angle' => $t['angle']];
            $slugs[] = "{$section}/{$t['slug']}";
            $seen[] = $norm;
            $added++;
            $this->line("+ {$t['title']} ({$t['slug']})");
        }

        file_put_contents($path, json_encode($topics, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE)."\n");
        $this->info("Added {$added} topic(s) to {$path}.");

        return self::SUCCESS;
    }

    /** Title reduced to its sorted keywords, so reworded duplicates are caught. */
    private function norm(string $title): string
    {
        $stop = ['the', 'a', 'an', 'and', 'or', 'of', 'in', 'for', 'to', 'explained', 'interview', 'questions', 'guide', 'what', 'is', 'how', 'vs'];
        $words = array_diff(explode('-', Str::slug($title)), $stop);
        sort($words);

        return implode(' ', $words);
    }
}
