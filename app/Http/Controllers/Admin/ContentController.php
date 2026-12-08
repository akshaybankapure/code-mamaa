<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\Track;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class ContentController extends Controller
{
    public function index(): Response
    {
        $tracks = Track::with(['skills' => fn ($q) => $q->orderBy('position')->withCount([
            'questions as mcq_count' => fn ($q) => $q->where('type', 'mcq'),
            'questions as explain_count' => fn ($q) => $q->where('type', 'explain'),
        ])->with('lesson:id,skill_id,title,updated_at')])->orderBy('position')->get();

        return Inertia::render('Admin/Content/Index', [
            'tracks' => $tracks->map(fn ($t) => [
                'id' => $t->id,
                'name' => $t->name,
                'skills' => $t->skills->map(fn ($s) => [
                    'id' => $s->id,
                    'name' => $s->name,
                    'slug' => $s->slug,
                    'mcq' => $s->mcq_count,
                    'explain' => $s->explain_count,
                    'lesson' => $s->lesson ? [
                        'id' => $s->lesson->id,
                        'title' => $s->lesson->title,
                        'updated' => $s->lesson->updated_at?->toDateString(),
                    ] : null,
                ]),
            ]),
        ]);
    }

    public function edit(Lesson $lesson): Response
    {
        return Inertia::render('Admin/Content/Edit', [
            'lesson' => [
                'id' => $lesson->id,
                'skill' => $lesson->skill->name,
                'skill_slug' => $lesson->skill->slug,
                'title' => $lesson->title,
                'intuition' => $lesson->intuition,
                'key_points' => implode("\n", $lesson->key_points ?? []),
                'interview_angle' => $lesson->interview_angle,
                'minutes' => $lesson->minutes,
            ],
        ]);
    }

    public function update(Request $request, Lesson $lesson): RedirectResponse
    {
        $data = $request->validate([
            'title' => ['required', 'string', 'max:255'],
            'intuition' => ['required', 'string', 'max:10000'],
            'key_points' => ['required', 'string', 'max:5000'],
            'interview_angle' => ['required', 'string', 'max:5000'],
            'minutes' => ['required', 'integer', 'min:1', 'max:120'],
        ]);
        $data['key_points'] = array_values(array_filter(array_map('trim', explode("\n", $data['key_points']))));

        $lesson->update($data);
        AdminAction::record('content.lesson_updated', $lesson, ['skill' => $lesson->skill->slug]);

        return redirect()->route('admin.content.index')->with('status', "Lesson \"{$lesson->title}\" saved.");
    }
}
