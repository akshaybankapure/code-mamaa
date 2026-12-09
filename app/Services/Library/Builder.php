<?php

namespace App\Services\Library;

use Illuminate\Support\Collection;
use Illuminate\Support\Facades\File;
use Illuminate\Support\Str;
use League\CommonMark\GithubFlavoredMarkdownConverter;
use RuntimeException;

/**
 * Renders the library to static files under public/<library.path>/ and writes public/sitemap.xml.
 * The web server then serves those files directly, so visitors never touch PHP or the database.
 */
class Builder
{
    private ?GithubFlavoredMarkdownConverter $converter = null;

    private ?string $cssFile = null;

    private ?string $jsFile = null;

    /** @var Collection<string, Page>|null */
    private ?Collection $pages = null;

    public function __construct(private Library $library, private ?string $publicPath = null) {}

    public function outputPath(): string
    {
        return rtrim($this->publicPath ?? public_path(), '/').'/'.config('library.path');
    }

    /**
     * Render every page into a fresh folder, then swap it in so visitors never see a half-built library.
     *
     * @return array{pages: int, sections: int, flagged: int}
     */
    public function buildAll(): array
    {
        $this->pages = $this->library->all();
        $final = $this->outputPath();
        $tmp = $final.'.__build';
        File::deleteDirectory($tmp);
        File::ensureDirectoryExists($tmp);

        $this->writeAssets($tmp);
        foreach ($this->pages as $page) {
            $this->write("{$tmp}/{$page->section}/{$page->slug}/index.html", $this->renderPage($page));
        }
        foreach (array_keys($this->library->sections()) as $section) {
            $this->write("{$tmp}/{$section}/index.html", $this->renderSection($section));
        }
        $this->write("{$tmp}/index.html", $this->renderHub());
        $this->write("{$tmp}/manifest.json", $this->manifest());

        $old = $final.'.__old';
        File::deleteDirectory($old);
        if (is_dir($final) && ! rename($final, $old)) {
            throw new RuntimeException("Could not move {$final} aside");
        }
        if (! rename($tmp, $final)) {
            throw new RuntimeException("Could not move {$tmp} into place");
        }
        File::deleteDirectory($old);
        $this->writeSitemap();

        return [
            'pages' => $this->pages->count(),
            'sections' => count($this->library->sections()),
            'flagged' => $this->pages->reject->indexable()->count(),
        ];
    }

    /** Write or refresh one page plus the listings that mention it (used when an admin publishes). */
    public function publish(Page $page): void
    {
        $this->pages = $this->library->all();
        $this->pages->put($page->key(), $page);
        $root = $this->outputPath();
        if (! is_dir($root)) {
            $this->buildAll();

            return;
        }
        $this->writeAssets($root);
        $this->write("{$root}/{$page->section}/{$page->slug}/index.html", $this->renderPage($page));
        $this->refreshListings($page->section);
    }

    /** Remove one page's HTML and refresh the listings (used when an admin unpublishes or deletes). */
    public function remove(string $section, string $slug): void
    {
        $this->pages = $this->library->all()->forget("{$section}/{$slug}");
        $root = $this->outputPath();
        File::deleteDirectory("{$root}/{$section}/{$slug}");
        if (is_dir($root)) {
            $this->refreshListings($section);
        }
    }

    private function refreshListings(string $section): void
    {
        $root = $this->outputPath();
        $this->write("{$root}/{$section}/index.html", $this->renderSection($section));
        $this->write("{$root}/index.html", $this->renderHub());
        $this->write("{$root}/manifest.json", $this->manifest());
        $this->writeSitemap();
    }

    /** Page list the app reads for reading progress and related links, so it never parses markdown per request. */
    public function manifest(): string
    {
        return json_encode($this->pages()->map(fn (Page $p) => [
            'section' => $p->section,
            'slug' => $p->slug,
            'title' => $p->title,
            'track' => $p->track,
        ])->values(), JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
    }

    public function renderPage(Page $page): string
    {
        $sections = $this->library->sections();
        $sectionPages = $this->pages()->where('section', $page->section)->values();
        $index = $sectionPages->search(fn (Page $p) => $p->key() === $page->key());

        [$html, $toc] = $this->markdown($page->body);
        $faqs = array_map(fn ($f) => ['q' => $f['q'], 'a' => Page::plain($f['a'])], $page->faqs());

        $crumbs = [
            ['name' => 'Library', 'url' => $this->url()],
            ['name' => $sections[$page->section]['label'], 'url' => $this->url($page->section)],
            ['name' => $page->title, 'url' => $this->url($page->section, $page->slug)],
        ];

        $jsonLd = [
            [
                '@context' => 'https://schema.org',
                '@type' => in_array($page->section, ['concepts', 'dsa-patterns', 'cheat-sheets'], true) ? 'TechArticle' : 'Article',
                'headline' => Str::limit($page->title, 110, ''),
                'description' => $page->description,
                'url' => $this->url($page->section, $page->slug),
                'mainEntityOfPage' => $this->url($page->section, $page->slug),
                'inLanguage' => 'en',
                'isAccessibleForFree' => true,
                'dateModified' => $page->updated,
                'author' => ['@type' => 'Organization', 'name' => config('library.brand'), 'url' => $this->home()],
                'publisher' => ['@type' => 'Organization', 'name' => config('library.brand'), 'url' => $this->home()],
            ],
            $this->breadcrumbLd($crumbs),
        ];
        if ($faqs) {
            $jsonLd[] = [
                '@context' => 'https://schema.org',
                '@type' => 'FAQPage',
                'mainEntity' => array_map(fn ($f) => [
                    '@type' => 'Question',
                    'name' => $f['q'],
                    'acceptedAnswer' => ['@type' => 'Answer', 'text' => $f['a']],
                ], $faqs),
            ];
        }

        return view('library.page', [
            'page' => $page,
            'html' => $html,
            'toc' => $toc,
            'section' => $sections[$page->section],
            'trackLabel' => $page->track ? (config('library.tracks')[$page->track] ?? null) : null,
            'crumbs' => $crumbs,
            'related' => $this->related($page),
            // DSA pattern pages link to the matching problem set in the app (login required).
            'practice' => $page->section === 'dsa-patterns' && isset(config('dsa.patterns', [])[$page->slug])
                ? $this->home().'/dsa?pattern='.$page->slug : null,
            'prev' => $index !== false && $index > 0 ? $sectionPages[$index - 1] : null,
            'next' => $index !== false && $index < $sectionPages->count() - 1 ? $sectionPages[$index + 1] : null,
            'meta' => $this->meta($page->title.' | '.config('library.brand'), $page->description, $this->url($page->section, $page->slug), 'article', $jsonLd, $page->indexable()),
        ] + $this->shared())->render();
    }

    public function renderSection(string $section): string
    {
        $info = $this->library->sections()[$section];
        $pages = $this->pages()->where('section', $section);
        $tracks = config('library.tracks');
        $groups = $pages->groupBy(fn (Page $p) => $p->track && isset($tracks[$p->track]) ? $p->track : 'other')
            ->sortBy(fn ($g, $track) => array_search($track, array_keys($tracks), true) === false ? 999 : array_search($track, array_keys($tracks), true));

        $crumbs = [
            ['name' => 'Library', 'url' => $this->url()],
            ['name' => $info['label'], 'url' => $this->url($section)],
        ];
        $title = "{$info['label']}: AI and ML interview prep";

        return view('library.section', [
            'key' => $section,
            'info' => $info,
            'groups' => $groups,
            'count' => $pages->count(),
            'crumbs' => $crumbs,
            'meta' => $this->meta(
                $title.' | '.config('library.brand'),
                Str::limit($info['intro'], 155),
                $this->url($section),
                'website',
                [$this->breadcrumbLd($crumbs), $this->itemListLd($pages)],
            ),
        ] + $this->shared())->render();
    }

    public function renderHub(): string
    {
        $sections = collect($this->library->sections())->map(fn ($info, $key) => $info + [
            'key' => $key,
            'pages' => $this->pages()->where('section', $key)->take(8)->values(),
            'count' => $this->pages()->where('section', $key)->count(),
        ]);
        $description = 'Free AI, ML, LLM, data science and DSA interview prep: concepts, interview questions with model answers, cheat sheets, comparisons and a glossary. No sign-up needed.';

        return view('library.hub', [
            'sectionsList' => $sections,
            'total' => $this->pages()->count(),
            'crumbs' => [['name' => 'Library', 'url' => $this->url()]],
            'meta' => $this->meta(
                'Free AI and ML interview prep library | '.config('library.brand'),
                $description,
                $this->url(),
                'website',
                [[
                    '@context' => 'https://schema.org',
                    '@type' => 'CollectionPage',
                    'name' => 'AI and ML interview prep library',
                    'description' => $description,
                    'url' => $this->url(),
                    'isAccessibleForFree' => true,
                ]],
            ),
        ] + $this->shared())->render();
    }

    public function sitemap(): string
    {
        $urls = [['loc' => $this->home().'/', 'lastmod' => null], ['loc' => $this->url(), 'lastmod' => null]];
        foreach (array_keys($this->library->sections()) as $section) {
            $urls[] = ['loc' => $this->url($section), 'lastmod' => null];
        }
        foreach ($this->pages()->filter->indexable() as $page) {
            $urls[] = ['loc' => $this->url($page->section, $page->slug), 'lastmod' => $page->updated];
        }

        $xml = '<?xml version="1.0" encoding="UTF-8"?>'."\n".'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'."\n";
        foreach ($urls as $u) {
            $xml .= '  <url><loc>'.e($u['loc']).'</loc>'.($u['lastmod'] ? '<lastmod>'.e($u['lastmod']).'</lastmod>' : '')."</url>\n";
        }

        return $xml."</urlset>\n";
    }

    /**
     * Up to six related pages: the ones named in front matter first, then the same track
     * in other sections (comparisons, questions, glossary), then the same track in this section.
     *
     * @return Collection<int, Page>
     */
    public function related(Page $page, int $limit = 6): Collection
    {
        $pages = $this->pages();
        $picked = collect($page->related)->map(fn ($key) => $pages->get($key))->filter();
        if ($page->track) {
            $sameTrack = $pages->filter(fn (Page $p) => $p->track === $page->track && $p->key() !== $page->key())
                ->sortBy(fn (Page $p) => [$p->section === $page->section ? 1 : 0, crc32($page->slug.'|'.$p->slug)]);
            $picked = $picked->concat($sameTrack);
        }

        return $picked->unique(fn (Page $p) => $p->key())
            ->reject(fn (Page $p) => $p->key() === $page->key())
            ->take($limit)->values();
    }

    /**
     * Markdown to HTML with ids on h2/h3, links to missing library pages turned into plain text,
     * external links marked nofollow, and a table of contents from the h2s.
     *
     * @return array{0: string, 1: list<array{id: string, text: string}>}
     */
    public function markdown(string $markdown): array
    {
        $this->converter ??= new GithubFlavoredMarkdownConverter([
            'html_input' => 'escape',
            'allow_unsafe_links' => false,
            'max_nesting_level' => 20,
        ]);

        $prefix = '/'.config('library.path').'/';
        $markdown = preg_replace_callback('/\[([^\]]+)\]\((\/[^)\s]*)\)/', function ($m) use ($prefix) {
            if (! str_starts_with($m[2], $prefix)) {
                return $m[0];
            }
            $parts = array_values(array_filter(explode('/', substr($m[2], strlen($prefix)))));
            $exists = match (count($parts)) {
                0 => true,
                1 => isset($this->library->sections()[$parts[0]]),
                2 => $this->pages()->has($parts[0].'/'.$parts[1]),
                default => false,
            };

            return $exists ? '['.$m[1].']('.$prefix.implode('/', $parts).($parts ? '/' : '').')' : $m[1];
        }, $markdown);

        $html = (string) $this->converter->convert($markdown);

        $toc = [];
        $used = [];
        $html = preg_replace_callback('/<h([23])>(.*?)<\/h\1>/s', function ($m) use (&$toc, &$used) {
            $text = html_entity_decode(strip_tags($m[2]), ENT_QUOTES);
            $id = Str::slug($text) ?: 'section';
            $base = $id;
            for ($i = 2; isset($used[$id]); $i++) {
                $id = "{$base}-{$i}";
            }
            $used[$id] = true;
            if ($m[1] === '2') {
                $toc[] = ['id' => $id, 'text' => $text];
            }

            return "<h{$m[1]} id=\"{$id}\">{$m[2]}</h{$m[1]}>";
        }, $html);

        $html = preg_replace('/<a href="(https?:\/\/[^"]+)"/', '<a href="$1" rel="nofollow noopener" target="_blank"', $html);
        $html = str_replace('<table>', '<div class="table-wrap"><table>', str_replace('</table>', '</table></div>', $html));

        return [$html, $toc];
    }

    public function url(?string $section = null, ?string $slug = null): string
    {
        $path = '/'.config('library.path').'/';
        if ($section) {
            $path .= $section.'/';
        }
        if ($slug) {
            $path .= $slug.'/';
        }

        return $this->home().$path;
    }

    private function home(): string
    {
        return rtrim(config('app.url'), '/');
    }

    /** @return Collection<string, Page> */
    private function pages(): Collection
    {
        return $this->pages ??= $this->library->all();
    }

    /** @return array<string, mixed> */
    private function shared(): array
    {
        return [
            'home' => $this->home(),
            'libraryUrl' => $this->url(),
            'brand' => config('library.brand'),
            'cta' => config('library.cta'),
            'navSections' => collect($this->library->sections())->map(fn ($s, $k) => ['label' => $s['label'], 'url' => $this->url($k)]),
            'css' => '/'.config('library.path').'/assets/'.$this->cssFile(),
            'js' => '/'.config('library.path').'/assets/'.$this->jsFile(),
            'year' => now()->year,
        ];
    }

    /** @param  list<array<string, mixed>>  $jsonLd */
    private function meta(string $title, string $description, string $canonical, string $type, array $jsonLd, bool $index = true): array
    {
        return compact('title', 'description', 'canonical', 'type', 'index') + [
            'jsonLd' => array_map(
                fn ($ld) => json_encode(array_filter($ld, fn ($v) => $v !== null), JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE | JSON_HEX_TAG),
                $jsonLd,
            ),
        ];
    }

    /** @param  list<array{name: string, url: string}>  $crumbs */
    private function breadcrumbLd(array $crumbs): array
    {
        return [
            '@context' => 'https://schema.org',
            '@type' => 'BreadcrumbList',
            'itemListElement' => array_map(fn ($c, $i) => [
                '@type' => 'ListItem',
                'position' => $i + 1,
                'name' => $c['name'],
                'item' => $c['url'],
            ], $crumbs, array_keys($crumbs)),
        ];
    }

    private function itemListLd(Collection $pages): array
    {
        return [
            '@context' => 'https://schema.org',
            '@type' => 'ItemList',
            'itemListElement' => $pages->values()->take(200)->map(fn (Page $p, $i) => [
                '@type' => 'ListItem',
                'position' => $i + 1,
                'url' => $this->url($p->section, $p->slug),
                'name' => $p->title,
            ])->all(),
        ];
    }

    private function cssFile(): string
    {
        return $this->cssFile ??= 'library-'.substr(md5_file(resource_path('library/library.css')), 0, 10).'.css';
    }

    private function jsFile(): string
    {
        return $this->jsFile ??= 'library-'.substr(md5_file(resource_path('library/library.js')), 0, 10).'.js';
    }

    private function writeAssets(string $root): void
    {
        $this->write("{$root}/assets/".$this->jsFile(), file_get_contents(resource_path('library/library.js')));
        $this->write("{$root}/assets/".$this->cssFile(), file_get_contents(resource_path('library/library.css')));
        $this->write("{$root}/.htaccess", file_get_contents(resource_path('library/htaccess')));
    }

    private function writeSitemap(): void
    {
        $this->write(rtrim($this->publicPath ?? public_path(), '/').'/sitemap.xml', $this->sitemap());
    }

    private function write(string $path, string $contents): void
    {
        File::ensureDirectoryExists(dirname($path));
        $tmp = $path.'.tmp'.getmypid();
        file_put_contents($tmp, $contents);
        rename($tmp, $path);
    }
}
