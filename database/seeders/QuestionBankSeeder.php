<?php

namespace Database\Seeders;

use App\Models\AdminAction;
use App\Models\Question;
use App\Models\Skill;
use Illuminate\Database\Seeder;
use Illuminate\Support\Facades\DB;

/**
 * Adds the extra practice questions in database/seeders/content/questions/*.php to each skill.
 * Runs on every deploy but loads each skill's bank only once (logged as an admin action), so
 * questions an admin later edits or deletes in the studio are never brought back. Questions with
 * the same prompt as one the skill already has are skipped.
 */
class QuestionBankSeeder extends Seeder
{
    public const ACTION = 'content.question_bank_loaded';

    public function run(): void
    {
        $skills = Skill::all()->keyBy('slug');
        $loaded = AdminAction::where('action', self::ACTION)->where('target_type', 'Skill')->pluck('target_id')->flip();

        foreach (glob(__DIR__.'/content/questions/*.php') ?: [] as $file) {
            foreach (require $file as $slug => $bank) {
                $skill = $skills->get($slug);
                if (! $skill || $loaded->has($skill->id)) {
                    continue;
                }

                $added = DB::transaction(function () use ($skill, $bank) {
                    $have = Question::where('skill_id', $skill->id)->pluck('prompt')->map(fn ($p) => self::key($p))->flip();
                    $added = 0;
                    foreach ($bank['mcq'] ?? [] as [$difficulty, $prompt, $options, $answer, $explanation]) {
                        if ($have->has(self::key($prompt))) {
                            continue;
                        }
                        Question::create([
                            'skill_id' => $skill->id, 'type' => Question::MCQ, 'difficulty' => $difficulty,
                            'prompt' => $prompt, 'options' => $options, 'answer_index' => $answer, 'explanation' => $explanation,
                        ]);
                        $added++;
                    }
                    foreach ($bank['explain'] ?? [] as [$difficulty, $prompt, $rubric]) {
                        if ($have->has(self::key($prompt))) {
                            continue;
                        }
                        Question::create([
                            'skill_id' => $skill->id, 'type' => Question::EXPLAIN, 'difficulty' => $difficulty,
                            'prompt' => $prompt, 'rubric' => $rubric,
                        ]);
                        $added++;
                    }

                    return $added;
                });

                AdminAction::record(self::ACTION, $skill, ['added' => $added, 'file' => basename($file)]);
            }
        }
    }

    private static function key(string $prompt): string
    {
        return strtolower(preg_replace('/\W+/', '', $prompt));
    }
}
