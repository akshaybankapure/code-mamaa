<?php

namespace Database\Seeders;

use App\Models\DsaProblem;
use App\Services\Dsa\StarterCode;
use Illuminate\Database\Seeder;
use Illuminate\Support\Facades\DB;

/**
 * Starter DSA problem bank. Adds problems that are missing and leaves existing ones alone,
 * so edits made in the admin area survive a re-run. The one exception: a problem that has no
 * pattern yet (it predates patterns) gets its pattern, company tags and list position filled in.
 */
class DsaSeeder extends Seeder
{
    public function run(): void
    {
        $problems = json_decode(file_get_contents(__DIR__.'/content/dsa-problems.json'), true, flags: JSON_THROW_ON_ERROR);

        foreach ($problems as $p) {
            $existing = DsaProblem::where('slug', $p['slug'])->first();
            if ($existing) {
                if ($existing->pattern === null && isset($p['pattern'])) {
                    $existing->update([
                        'pattern' => $p['pattern'],
                        'companies' => $p['companies'] ?? [],
                        'position' => $p['position'] ?? $existing->position,
                    ]);
                }

                continue;
            }

            DB::transaction(function () use ($p) {
                $problem = DsaProblem::create([
                    'slug' => $p['slug'],
                    'title' => $p['title'],
                    'difficulty' => $p['difficulty'],
                    'pattern' => $p['pattern'] ?? null,
                    'topics' => $p['topics'],
                    'companies' => $p['companies'] ?? [],
                    'statement' => $p['statement'],
                    'constraints' => $p['constraints'] ?? [],
                    'hints' => $p['hints'] ?? [],
                    'approach' => $p['approach'] ?? null,
                    'mode' => $p['mode'] ?? 'function',
                    'entry' => $p['entry'],
                    'compare' => $p['compare'] ?? 'json',
                    'signature' => $p['signature'],
                    'starters' => StarterCode::generate($p['entry'], $p['signature']),
                    'is_published' => true,
                    'position' => $p['position'] ?? 0,
                ]);

                foreach ($p['tests'] as $i => $t) {
                    $problem->testCases()->create([
                        'input' => $t['input'],
                        'expected' => $t['expected'],
                        'is_sample' => $t['is_sample'],
                        'position' => $i,
                    ]);
                }
            });
        }
    }
}
