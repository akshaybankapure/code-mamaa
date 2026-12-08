<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\LibraryPage;
use App\Services\Library\Builder;
use App\Services\Library\Library;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Str;
use Illuminate\Validation\Rule;
use Illuminate\Validation\ValidationException;
use Inertia\Inertia;
use Inertia\Response;
use Throwable;

/**
 * Admin pages for the free library. Each page is one row (markdown); publishing writes it out
 * as static HTML, so the public never reads this table.
 */
class LibraryController extends Controller
{
    public function __construct(private Library $library, private Builder $builder) {}

    public function index(): Response
    {
        $files = $this->library->filePages();

        return Inertia::render('Admin/Library/Index', [
            'sections' => collect($this->library->sections())->map(fn ($s, $key) => [
                'key' => $key,
                'label' => $s['label'],
                'files' => $files->where('section', $key)->count(),
                'flagged' => $files->where('section', $key)->reject->indexable()->count(),
                'url' => $this->builder->url($key),
            ])->values(),
            'pages' => LibraryPage::latest('updated_at')->get()->map(fn (LibraryPage $p) => [
                'id' => $p->id,
                'title' => $p->title,
                'section' => $p->section,
                'slug' => $p->slug,
                'published' => $p->published_at !== null,
                'updated' => $p->updated_at?->toDateString(),
                'url' => $this->builder->url($p->section, $p->slug),
                'kb' => round(strlen($p->body) / 1024, 1),
            ]),
            'built' => is_file($this->builder->outputPath().'/index.html'),
            'libraryUrl' => $this->builder->url(),
        ]);
    }

    public function create(): Response
    {
        return $this->form(null);
    }

    public function edit(LibraryPage $libraryPage): Response
    {
        return $this->form($libraryPage);
    }

    public function store(Request $request): RedirectResponse
    {
        $page = LibraryPage::create($this->validated($request, null) + ['updated_by' => $request->user()->id]);
        AdminAction::record('library.page_created', $page, ['path' => "{$page->section}/{$page->slug}"]);

        return redirect()->route('admin.library.edit', $page)->with('status', 'Page saved as a draft. Publish it to put it live.');
    }

    public function update(Request $request, LibraryPage $libraryPage): RedirectResponse
    {
        $old = [$libraryPage->section, $libraryPage->slug];
        $libraryPage->update($this->validated($request, $libraryPage) + ['updated_by' => $request->user()->id]);
        AdminAction::record('library.page_updated', $libraryPage, ['path' => "{$libraryPage->section}/{$libraryPage->slug}"]);

        if ($libraryPage->published_at) {
            $error = $this->attempt(function () use ($libraryPage, $old) {
                if ($old !== [$libraryPage->section, $libraryPage->slug]) {
                    $this->builder->remove(...$old);
                }
                $this->builder->publish($libraryPage->toPage());
            });

            return back()->with($error ? 'error' : 'status', $error ?: 'Saved and updated on the live site.');
        }

        return back()->with('status', 'Draft saved.');
    }

    public function publish(LibraryPage $libraryPage): RedirectResponse
    {
        $libraryPage->update(['published_at' => $libraryPage->published_at ?? now()]);
        $error = $this->attempt(fn () => $this->builder->publish($libraryPage->toPage()));
        AdminAction::record('library.page_published', $libraryPage, ['path' => "{$libraryPage->section}/{$libraryPage->slug}"]);

        return back()->with($error ? 'error' : 'status', $error ?: 'Published. The page is live and in the sitemap.');
    }

    public function unpublish(LibraryPage $libraryPage): RedirectResponse
    {
        $libraryPage->update(['published_at' => null]);
        $error = $this->attempt(fn () => $this->builder->remove($libraryPage->section, $libraryPage->slug));
        AdminAction::record('library.page_unpublished', $libraryPage, ['path' => "{$libraryPage->section}/{$libraryPage->slug}"]);

        return back()->with($error ? 'error' : 'status', $error ?: 'Unpublished. The page is no longer on the site.');
    }

    public function destroy(LibraryPage $libraryPage): RedirectResponse
    {
        if ($libraryPage->published_at) {
            $this->attempt(fn () => $this->builder->remove($libraryPage->section, $libraryPage->slug));
        }
        AdminAction::record('library.page_deleted', $libraryPage, ['path' => "{$libraryPage->section}/{$libraryPage->slug}"]);
        $libraryPage->delete();

        return redirect()->route('admin.library.index')->with('status', 'Page deleted.');
    }

    public function rebuild(): RedirectResponse
    {
        $stats = null;
        $error = $this->attempt(function () use (&$stats) {
            $stats = $this->builder->buildAll();
        });
        AdminAction::record('library.rebuilt', null, $stats ?? []);

        return back()->with($error ? 'error' : 'status', $error ?: "Rebuilt {$stats['pages']} pages and the sitemap.");
    }

    public function preview(Request $request): JsonResponse
    {
        $body = (string) $request->validate(['body' => ['nullable', 'string', 'max:200000']])['body'];

        return response()->json(['html' => $this->builder->markdown($body)[0]]);
    }

    private function form(?LibraryPage $page): Response
    {
        return Inertia::render('Admin/Library/Edit', [
            'page' => $page ? [
                'id' => $page->id,
                'section' => $page->section,
                'slug' => $page->slug,
                'title' => $page->title,
                'description' => $page->description,
                'track' => $page->track,
                'related' => $page->related,
                'body' => $page->body,
                'published' => $page->published_at !== null,
                'url' => $this->builder->url($page->section, $page->slug),
                'words' => $page->toPage()->wordCount(),
            ] : null,
            'sections' => collect($this->library->sections())->map(fn ($s, $k) => ['key' => $k, 'label' => $s['label'], 'min_words' => $s['min_words']])->values(),
            'tracks' => config('library.tracks'),
        ]);
    }

    private function validated(Request $request, ?LibraryPage $page): array
    {
        $request->merge(['slug' => Str::slug((string) ($request->input('slug') ?: $request->input('title', '')))]);
        $data = $request->validate([
            'section' => ['required', Rule::in(array_keys($this->library->sections()))],
            'slug' => ['required', 'string', 'max:120', 'regex:/^[a-z0-9]+(-[a-z0-9]+)*$/',
                Rule::unique('library_pages', 'slug')->where('section', $request->input('section'))->ignore($page)],
            'title' => ['required', 'string', 'max:160'],
            'description' => ['required', 'string', 'min:50', 'max:300'],
            'track' => ['nullable', Rule::in(array_keys(config('library.tracks')))],
            'related' => ['nullable', 'string', 'max:500'],
            'body' => ['required', 'string', 'min:200', 'max:200000'],
        ]);

        if ($this->library->fileExists($data['section'], $data['slug'])) {
            throw ValidationException::withMessages(['slug' => 'A built-in library page already uses this address. Pick another slug.']);
        }

        return $data;
    }

    /** Run a build step; return an error message instead of failing the request. */
    private function attempt(callable $fn): ?string
    {
        try {
            $fn();

            return null;
        } catch (Throwable $e) {
            report($e);

            return 'Saved, but the static page could not be written ('.$e->getMessage().'). Try "Rebuild library".';
        }
    }
}
