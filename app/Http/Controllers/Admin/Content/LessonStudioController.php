<?php

namespace App\Http\Controllers\Admin\Content;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\LessonRevision;
use App\Services\Content\LessonBlocks;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Facades\Storage;
use Illuminate\Support\Str;
use Illuminate\Validation\ValidationException;
use Inertia\Inertia;
use Inertia\Response;

class LessonStudioController extends Controller
{
    public function edit(Lesson $lesson): Response
    {
        $lesson->load('skill.track');
        $working = $lesson->draft ?? ['title' => $lesson->title, 'minutes' => $lesson->minutes, 'blocks' => $lesson->blocks ?? []];

        return Inertia::render('Admin/Content/Studio', [
            'lesson' => [
                'id' => $lesson->id,
                'status' => $lesson->status(),
                'published_at' => $lesson->published_at?->toIso8601String(),
                'draft_updated_at' => $lesson->draft_updated_at?->toIso8601String(),
                'skill' => ['id' => $lesson->skill->id, 'name' => $lesson->skill->name, 'slug' => $lesson->skill->slug, 'track' => $lesson->skill->track->name],
            ],
            'working' => [
                'title' => $working['title'] ?? $lesson->title,
                'minutes' => (int) ($working['minutes'] ?? $lesson->minutes),
                'blocks' => $working['blocks'] ?? [],
                'source' => $working['source'] ?? null,
                'review_notes' => $working['review_notes'] ?? [],
            ],
            'revisions' => $lesson->revisions()->with('user:id,name')->limit(30)->get()->map(fn (LessonRevision $r) => [
                'id' => $r->id,
                'title' => $r->title,
                'by' => $r->user?->name,
                'at' => $r->created_at?->toIso8601String(),
                'blocks' => count($r->blocks ?? []),
            ]),
            'languages' => LessonBlocks::CODE_LANGUAGES,
        ]);
    }

    /** Autosave target: stores the working copy without touching what learners see. */
    public function saveDraft(Request $request, Lesson $lesson): JsonResponse
    {
        $draft = $this->validatedDraft($request) + $this->draftNotes($request, $lesson);
        $lesson->forceFill(['draft' => $draft, 'draft_updated_at' => now()])->save();

        return response()->json([
            'saved_at' => $lesson->draft_updated_at->toIso8601String(),
            'status' => $lesson->status(),
            'blocks' => $draft['blocks'],
        ]);
    }

    public function publish(Request $request, Lesson $lesson): RedirectResponse
    {
        $draft = $request->has('blocks') ? $this->validatedDraft($request) : $lesson->draft;
        if (! $draft) {
            return back()->with('status', 'Nothing new to publish.');
        }
        $problems = LessonBlocks::publishProblems($draft['blocks']);
        if ($problems) {
            throw ValidationException::withMessages(['publish' => $problems]);
        }

        DB::transaction(function () use ($lesson, $draft, $request) {
            $lesson->forceFill([
                'title' => $draft['title'],
                'minutes' => $draft['minutes'],
                'blocks' => $draft['blocks'],
                'draft' => null,
                'draft_updated_at' => null,
                'published_at' => now(),
            ])->save();
            LessonRevision::create([
                'lesson_id' => $lesson->id,
                'user_id' => $request->user()->id,
                'title' => $draft['title'],
                'minutes' => $draft['minutes'],
                'blocks' => $draft['blocks'],
                'created_at' => now(),
            ]);
        });
        AdminAction::record('content.lesson_published', $lesson, ['skill' => $lesson->skill->slug, 'blocks' => count($draft['blocks'])]);

        return back()->with('status', "Published \"{$lesson->title}\". Learners see it now.");
    }

    public function discard(Lesson $lesson): RedirectResponse
    {
        $lesson->forceFill(['draft' => null, 'draft_updated_at' => null])->save();

        return back()->with('status', 'Draft discarded. Showing the published lesson.');
    }

    public function restore(Lesson $lesson, LessonRevision $revision): RedirectResponse
    {
        abort_unless($revision->lesson_id === $lesson->id, 404);
        $lesson->forceFill([
            'draft' => ['title' => $revision->title, 'minutes' => $revision->minutes, 'blocks' => $revision->blocks],
            'draft_updated_at' => now(),
        ])->save();
        AdminAction::record('content.lesson_revision_restored', $lesson, ['revision' => $revision->id]);

        return back()->with('status', 'That version is loaded as a draft. Publish it to make it live.');
    }

    public function upload(Request $request): JsonResponse
    {
        $request->validate(['image' => ['required', 'file', 'mimes:jpg,jpeg,png,gif,webp', 'max:4096']]);
        $file = $request->file('image');
        $name = now()->format('Ym').'-'.Str::random(20).'.'.strtolower($file->extension());
        Storage::disk('local')->putFileAs('content-assets', $file, $name);
        AdminAction::record('content.image_uploaded', null, ['file' => $name]);

        return response()->json(['url' => '/content-assets/'.$name]);
    }

    /** Public: serves uploaded lesson images from private storage, so no storage symlink is needed. */
    public function asset(string $name)
    {
        abort_unless(preg_match('/^\d{6}-[A-Za-z0-9]{20}\.(jpe?g|png|gif|webp)$/', $name), 404);
        $path = 'content-assets/'.$name;
        abort_unless(Storage::disk('local')->exists($path), 404);

        return Storage::disk('local')->response($path, null, [
            'Cache-Control' => 'public, max-age=31536000, immutable',
            'X-Content-Type-Options' => 'nosniff',
        ]);
    }

    /**
     * Where the draft came from and the AI reviewer's open notes. Kept across autosaves until the
     * editor sends new values (an AI draft, a fresh review, or dismissing the notes).
     */
    private function draftNotes(Request $request, Lesson $lesson): array
    {
        $data = $request->validate([
            'source' => ['nullable', 'in:ai'],
            'review_notes' => ['nullable', 'array', 'max:8'],
            'review_notes.*.quote' => ['nullable', 'string', 'max:300'],
            'review_notes.*.problem' => ['required', 'string', 'max:600'],
            'review_notes.*.fix' => ['nullable', 'string', 'max:600'],
        ]);
        $previous = $lesson->draft ?? [];
        $source = $request->has('source') ? ($data['source'] ?? null) : ($previous['source'] ?? null);
        $notes = $request->has('review_notes')
            ? collect($data['review_notes'] ?? [])->map(fn ($n) => ['quote' => (string) ($n['quote'] ?? ''), 'problem' => $n['problem'], 'fix' => (string) ($n['fix'] ?? '')])->values()->all()
            : ($previous['review_notes'] ?? []);

        return array_filter(['source' => $source, 'review_notes' => $notes]);
    }

    private function validatedDraft(Request $request): array
    {
        $data = $request->validate([
            'title' => ['required', 'string', 'max:255'],
            'minutes' => ['required', 'integer', 'min:1', 'max:180'],
            'blocks' => ['present', 'array'],
        ]);

        return [
            'title' => trim($data['title']),
            'minutes' => (int) $data['minutes'],
            'blocks' => LessonBlocks::clean($data['blocks']),
        ];
    }
}
