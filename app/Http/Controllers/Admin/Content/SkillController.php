<?php

namespace App\Http\Controllers\Admin\Content;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\Question;
use App\Models\RoleSkillWeight;
use App\Models\Skill;
use App\Models\Track;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Str;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

class SkillController extends Controller
{
    public function show(Skill $skill): Response
    {
        $skill->load(['track', 'lesson', 'weights']);
        $questions = Question::where('skill_id', $skill->id)
            ->withCount(['assessmentAnswers', 'practiceAttempts'])
            ->orderBy('type')->orderBy('difficulty')->orderBy('id')->get();

        return Inertia::render('Admin/Content/Skill', [
            'skill' => [
                'id' => $skill->id,
                'slug' => $skill->slug,
                'name' => $skill->name,
                'summary' => $skill->summary,
                'track_id' => $skill->track_id,
                'track' => $skill->track->name,
                'weights' => collect(config('learning.roles'))->mapWithKeys(fn ($label, $role) => [
                    $role => (int) ($skill->weights->firstWhere('role', $role)?->weight ?? 0),
                ]),
                'lesson' => $skill->lesson ? ['id' => $skill->lesson->id, 'title' => $skill->lesson->title, 'status' => $skill->lesson->status()] : null,
                'learners' => DB::table('skill_masteries')->where('skill_id', $skill->id)->count(),
            ],
            'questions' => $questions->map(fn (Question $q) => [
                'id' => $q->id,
                'type' => $q->type,
                'difficulty' => $q->difficulty,
                'prompt' => $q->prompt,
                'options' => $q->options ?? [],
                'answer_index' => $q->answer_index,
                'explanation' => $q->explanation,
                'rubric' => $q->rubric ?? [],
                'answers' => $q->assessment_answers_count + $q->practice_attempts_count,
            ]),
            'tracks' => Track::orderBy('position')->get(['id', 'name']),
            'roles' => config('learning.roles'),
        ]);
    }

    public function store(Request $request): RedirectResponse
    {
        $data = $this->validated($request, null);

        $skill = DB::transaction(function () use ($data) {
            $skill = Skill::create([
                'track_id' => $data['track_id'],
                'slug' => $data['slug'],
                'name' => $data['name'],
                'summary' => $data['summary'],
                'position' => (int) Skill::where('track_id', $data['track_id'])->max('position') + 1,
            ]);
            $this->saveWeights($skill, $data['weights'] ?? []);
            Lesson::create(['skill_id' => $skill->id, 'title' => $skill->name, 'minutes' => 10, 'blocks' => null]);

            return $skill;
        });
        AdminAction::record('content.skill_created', $skill, ['slug' => $skill->slug]);

        return redirect()->route('admin.content.lessons.edit', $skill->lesson)->with('status', "Skill \"{$skill->name}\" created. Write its lesson below.");
    }

    public function update(Request $request, Skill $skill): RedirectResponse
    {
        $data = $this->validated($request, $skill);
        DB::transaction(function () use ($skill, $data) {
            if ($skill->track_id !== (int) $data['track_id']) {
                $skill->position = (int) Skill::where('track_id', $data['track_id'])->max('position') + 1;
            }
            $skill->fill(collect($data)->only(['track_id', 'slug', 'name', 'summary'])->all())->save();
            $this->saveWeights($skill, $data['weights'] ?? []);
        });
        AdminAction::record('content.skill_updated', $skill, ['slug' => $skill->slug]);

        return back()->with('status', 'Skill saved.');
    }

    public function move(Request $request, Skill $skill): RedirectResponse
    {
        $dir = $request->validate(['direction' => ['required', 'in:up,down']])['direction'];
        $ordered = Skill::where('track_id', $skill->track_id)->orderBy('position')->orderBy('id')->get()->values();
        $i = $ordered->search(fn ($s) => $s->id === $skill->id);
        $j = $dir === 'up' ? $i - 1 : $i + 1;
        if ($j >= 0 && $j < $ordered->count()) {
            [$ordered[$i], $ordered[$j]] = [$ordered[$j], $ordered[$i]];
            $ordered->each(fn ($s, $pos) => $s->update(['position' => $pos]));
        }

        return back();
    }

    public function destroy(Skill $skill): RedirectResponse
    {
        $used = DB::table('skill_masteries')->where('skill_id', $skill->id)->exists()
            || Question::where('skill_id', $skill->id)->where(fn ($q) => $q->whereHas('assessmentAnswers')->orWhereHas('practiceAttempts'))->exists();
        if ($used) {
            return back()->with('error', 'Learners have progress on this skill, so it cannot be deleted. Set its role weights to 0 to take it out of plans instead.');
        }

        AdminAction::record('content.skill_deleted', $skill, ['slug' => $skill->slug, 'name' => $skill->name]);
        $skill->delete();

        return redirect()->route('admin.content.index')->with('status', 'Skill deleted.');
    }

    private function saveWeights(Skill $skill, array $weights): void
    {
        foreach (array_keys(config('learning.roles')) as $role) {
            RoleSkillWeight::updateOrCreate(['role' => $role, 'skill_id' => $skill->id], ['weight' => (int) ($weights[$role] ?? 0)]);
        }
    }

    private function validated(Request $request, ?Skill $skill): array
    {
        $request->merge(['slug' => Str::slug($request->input('slug') ?: $request->input('name', ''))]);
        $rules = [
            'track_id' => ['required', 'integer', 'exists:tracks,id'],
            'name' => ['required', 'string', 'max:120'],
            'slug' => ['required', 'string', 'max:64', 'alpha_dash', Rule::unique('skills', 'slug')->ignore($skill)],
            'summary' => ['required', 'string', 'max:500'],
            'weights' => ['array'],
        ];
        foreach (array_keys(config('learning.roles')) as $role) {
            $rules["weights.{$role}"] = ['nullable', 'integer', 'min:0', 'max:5'];
        }

        return $request->validate($rules);
    }
}
