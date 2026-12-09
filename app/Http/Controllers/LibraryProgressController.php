<?php

namespace App\Http\Controllers;

use App\Services\Library\Library;
use App\Services\Library\LibraryIndex;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\DB;
use Inertia\Inertia;
use Inertia\Response;

/** Reading progress through the free library for signed-in learners. */
class LibraryProgressController extends Controller
{
    public function index(Request $request, LibraryIndex $index, Library $library): Response
    {
        $reads = DB::table('library_reads')->where('user_id', $request->user()->id)->pluck('created_at', 'page');
        $entries = $index->entries();
        $tracks = config('library.tracks');

        $sections = collect($library->sections())->map(function ($s, $key) use ($entries, $reads, $tracks) {
            $pages = $entries->where('section', $key)->sortBy('title', SORT_NATURAL | SORT_FLAG_CASE)->values()
                ->map(fn ($e) => $e + ['read' => $reads->has($e['key']), 'track_label' => $tracks[$e['track']] ?? null]);

            return [
                'key' => $key,
                'label' => $s['label'],
                'intro' => $s['intro'] ?? null,
                'url' => '/'.trim(config('library.path'), '/')."/{$key}/",
                'total' => $pages->count(),
                'read' => $pages->where('read', true)->count(),
                'pages' => $pages,
            ];
        })->filter(fn ($s) => $s['total'] > 0)->values();

        $recent = $reads->sortDesc()->keys()->filter(fn ($k) => $entries->has($k))->take(5)
            ->map(fn ($k) => $entries[$k] + ['read_at' => (string) $reads[$k]])->values();

        return Inertia::render('Library/Progress', [
            'sections' => $sections,
            'totals' => ['read' => $sections->sum('read'), 'total' => $sections->sum('total')],
            'recent' => $recent,
            'hubUrl' => '/'.trim(config('library.path'), '/').'/',
        ]);
    }

    public function reads(Request $request): JsonResponse
    {
        return response()->json([
            'reads' => DB::table('library_reads')->where('user_id', $request->user()->id)->pluck('page'),
        ]);
    }

    public function store(Request $request, LibraryIndex $index): JsonResponse
    {
        $data = $request->validate(['page' => ['required', 'string', 'max:191']]);
        abort_unless($index->has($data['page']), 422, 'Unknown library page.');

        DB::table('library_reads')->insertOrIgnore([
            'user_id' => $request->user()->id,
            'page' => $data['page'],
            'created_at' => now(),
        ]);

        return response()->json(['read' => true]);
    }
}
