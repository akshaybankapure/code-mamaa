<?php

namespace App\Http\Controllers\Admin\Content;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Track;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Str;
use Illuminate\Validation\Rule;

class TrackController extends Controller
{
    public function store(Request $request): RedirectResponse
    {
        $data = $this->validated($request, null);
        $track = Track::create($data + ['position' => (int) Track::max('position') + 1]);
        AdminAction::record('content.track_created', $track, ['slug' => $track->slug]);

        return back()->with('status', "Track \"{$track->name}\" created.");
    }

    public function update(Request $request, Track $track): RedirectResponse
    {
        $track->update($this->validated($request, $track));
        AdminAction::record('content.track_updated', $track, ['slug' => $track->slug]);

        return back()->with('status', "Track \"{$track->name}\" saved.");
    }

    public function move(Request $request, Track $track): RedirectResponse
    {
        $dir = $request->validate(['direction' => ['required', 'in:up,down']])['direction'];
        $ordered = Track::orderBy('position')->orderBy('id')->get()->values();
        $i = $ordered->search(fn ($t) => $t->id === $track->id);
        $j = $dir === 'up' ? $i - 1 : $i + 1;
        if ($j >= 0 && $j < $ordered->count()) {
            [$ordered[$i], $ordered[$j]] = [$ordered[$j], $ordered[$i]];
            $ordered->each(fn ($t, $pos) => $t->update(['position' => $pos]));
        }

        return back();
    }

    public function destroy(Track $track): RedirectResponse
    {
        if ($track->skills()->exists()) {
            return back()->with('error', 'Move or delete this track\'s skills first.');
        }
        AdminAction::record('content.track_deleted', $track, ['slug' => $track->slug]);
        $track->delete();

        return back()->with('status', 'Track deleted.');
    }

    private function validated(Request $request, ?Track $track): array
    {
        $request->merge(['slug' => Str::slug($request->input('slug') ?: $request->input('name', ''))]);

        return $request->validate([
            'name' => ['required', 'string', 'max:120'],
            'slug' => ['required', 'string', 'max:64', 'alpha_dash', Rule::unique('tracks', 'slug')->ignore($track)],
            'description' => ['required', 'string', 'max:1000'],
        ]);
    }
}
