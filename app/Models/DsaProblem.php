<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Builder;
use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\HasMany;

class DsaProblem extends Model
{
    public const MODES = ['function', 'stdio'];

    public const COMPARES = ['json', 'json-unordered', 'trimmed', 'exact'];

    protected $guarded = [];

    protected function casts(): array
    {
        return [
            'topics' => 'array',
            'companies' => 'array',
            'constraints' => 'array',
            'hints' => 'array',
            'signature' => 'array',
            'starters' => 'array',
            'is_published' => 'boolean',
        ];
    }

    public function getRouteKeyName(): string
    {
        return 'slug';
    }

    public function testCases(): HasMany
    {
        return $this->hasMany(DsaTestCase::class)->orderBy('position')->orderBy('id');
    }

    public function submissions(): HasMany
    {
        return $this->hasMany(DsaSubmission::class);
    }

    public function scopePublished(Builder $query): Builder
    {
        return $query->where('is_published', true);
    }

    /** Pattern keys in roadmap order. */
    public static function patternKeys(): array
    {
        return array_keys(config('dsa.patterns'));
    }

    /** Languages offered right now: the configured ones, minus Java while its compiler isn't deployed. */
    public static function languages(): array
    {
        return array_values(array_filter(
            config('dsa.languages'),
            fn ($lang) => $lang !== 'java' || is_file(public_path('runner/teavm/runtime-classlib-teavm.bin')),
        ));
    }

    /** Settings the browser runner needs, for the languages this site offers. */
    public function runnerConfig(): array
    {
        return [
            'mode' => $this->mode,
            'entry' => $this->mode === 'function' ? $this->entry : null,
            // Which arguments to build as linked lists or trees. JavaScript otherwise relies on the
            // JSDoc in the learner's code, which they may have deleted.
            'argTypes' => $this->mode === 'function'
                ? collect($this->signature['params'] ?? [])->map(fn ($p) => in_array($p[1], ['ListNode', 'TreeNode'], true) ? $p[1] : null)->all()
                : null,
            'compare' => $this->compare,
            'timeoutMs' => (int) config('dsa.timeout_ms'),
            'memoryLimitMb' => (int) config('dsa.memory_limit_mb'),
        ];
    }

    /** Starter code for the enabled languages only. */
    public function enabledStarters(): array
    {
        $starters = $this->starters ?? [];

        return collect(self::languages())
            ->mapWithKeys(fn ($lang) => [$lang => $starters[$lang] ?? ''])
            ->all();
    }
}
