<?php

namespace App\Services\Library;

use Illuminate\Support\Collection;
use Illuminate\Support\Str;

/**
 * The list of library pages for the signed-in app (progress, related reading). Reads the small
 * manifest.json that library:build writes next to the static pages; falls back to the markdown
 * sources only when the library has not been built yet.
 */
class LibraryIndex
{
    /** @var Collection<string, array{section: string, slug: string, title: string, track: ?string, key: string, url: string}>|null */
    private ?Collection $entries = null;

    public function __construct(private Library $library, private Builder $builder) {}

    /** @return Collection<string, array{section: string, slug: string, title: string, track: ?string, key: string, url: string}> */
    public function entries(): Collection
    {
        if ($this->entries) {
            return $this->entries;
        }
        $file = $this->builder->outputPath().'/manifest.json';
        $rows = is_file($file) ? json_decode((string) file_get_contents($file), true) : null;
        if (! is_array($rows)) {
            $rows = $this->library->all()->map(fn (Page $p) => ['section' => $p->section, 'slug' => $p->slug, 'title' => $p->title, 'track' => $p->track])->values()->all();
        }
        $base = '/'.trim(config('library.path'), '/').'/';

        return $this->entries = collect($rows)
            ->filter(fn ($r) => isset($r['section'], $r['slug'], $r['title']) && isset($this->library->sections()[$r['section']]))
            ->mapWithKeys(fn ($r) => ["{$r['section']}/{$r['slug']}" => [
                'section' => $r['section'],
                'slug' => $r['slug'],
                'title' => $r['title'],
                'track' => $r['track'] ?? null,
                'key' => "{$r['section']}/{$r['slug']}",
                'url' => $base."{$r['section']}/{$r['slug']}/",
            ]]);
    }

    public function has(string $key): bool
    {
        return $this->entries()->has($key);
    }

    /** Pages in a track that share the most words with the given text (for "Further reading" on a lesson). */
    public function relatedTo(?string $track, string $text, int $limit = 4): Collection
    {
        $words = $this->words($text);
        $inTrack = $this->entries()->where('track', $track);
        $scored = $inTrack->map(fn ($e) => $e + ['score' => count(array_intersect($words, $this->words($e['title'].' '.$e['slug'])))])
            ->sortByDesc('score');
        $matches = $scored->where('score', '>', 0);
        // Fill up with the track's concept and interview pages when few titles match.
        $fill = $scored->where('score', 0)->whereIn('section', ['concepts', 'interview-questions', 'cheat-sheets']);

        return $matches->concat($fill)->take($limit)->map(fn ($e) => collect($e)->except('score')->all())->values();
    }

    /** @return list<string> */
    private function words(string $text): array
    {
        $stop = ['and', 'the', 'for', 'with', 'how', 'what', 'from', 'vs', 'versus', 'explained', 'basics', 'interview', 'questions', 'guide', 'sheet', 'cheat', 'your', 'into', 'using'];

        return array_values(array_unique(array_filter(
            preg_split('/[^a-z0-9]+/', Str::lower(Str::ascii($text))),
            fn ($w) => strlen($w) > 2 && ! in_array($w, $stop, true),
        )));
    }
}
