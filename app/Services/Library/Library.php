<?php

namespace App\Services\Library;

use App\Models\LibraryPage;
use Illuminate\Support\Collection;
use Illuminate\Support\Facades\Schema;
use Throwable;

/**
 * Loads every library page: markdown files from the repo plus published admin pages.
 * Only `library:build` and admin publishing use this; visitors get prebuilt HTML.
 */
class Library
{
    public function sourcePath(): string
    {
        return rtrim(config('library.source'), '/');
    }

    /** @return array<string, array<string, mixed>> */
    public function sections(): array
    {
        return config('library.sections');
    }

    /** @return Collection<string, Page> keyed by "section/slug", sorted by section then title */
    public function all(bool $withAdminPages = true): Collection
    {
        $pages = $this->filePages();
        if ($withAdminPages) {
            foreach ($this->adminPages() as $page) {
                // Repo files win on a clash; the admin form refuses clashing slugs anyway.
                $pages->put($page->key(), $pages->get($page->key(), $page));
            }
        }

        $order = array_flip(array_keys($this->sections()));

        return $pages->sortBy(fn (Page $p) => sprintf('%02d %s', $order[$p->section] ?? 99, mb_strtolower($p->title)));
    }

    /** @return Collection<string, Page> */
    public function filePages(): Collection
    {
        $pages = collect();
        foreach (array_keys($this->sections()) as $section) {
            foreach (glob($this->sourcePath()."/{$section}/*.md") ?: [] as $file) {
                $slug = basename($file, '.md');
                $page = Page::fromMarkdown($section, $slug, file_get_contents($file));
                $pages->put($page->key(), $page);
            }
        }

        return $pages;
    }

    /** @return Collection<int, Page> */
    public function adminPages(): Collection
    {
        try {
            if (! Schema::hasTable('library_pages')) {
                return collect();
            }

            return LibraryPage::query()->whereNotNull('published_at')->get()->map->toPage();
        } catch (Throwable) {
            // No database (for example a CI build step): build from the repo files alone.
            return collect();
        }
    }

    public function fileExists(string $section, string $slug): bool
    {
        return is_file($this->sourcePath()."/{$section}/{$slug}.md");
    }

    public function writeFile(Page $page): void
    {
        $dir = $this->sourcePath().'/'.$page->section;
        if (! is_dir($dir)) {
            mkdir($dir, 0755, true);
        }
        file_put_contents("{$dir}/{$page->slug}.md", $page->toMarkdown());
    }
}
