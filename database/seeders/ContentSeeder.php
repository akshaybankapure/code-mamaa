<?php

namespace Database\Seeders;

use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\Question;
use App\Models\RoleSkillWeight;
use App\Models\Skill;
use App\Models\Track;
use App\Services\Content\LessonBlocks;
use Illuminate\Database\Seeder;
use Illuminate\Support\Facades\DB;

/**
 * Loads the starter curriculum from database/seeders/content/*.php.
 * Safe to re-run: tracks and skills are matched by slug, and each skill's lesson and questions are replaced.
 *
 * ASSUMPTION: this is first-draft seed content (8 tracks, 24 skills) awaiting expert review;
 * the plan targets about 60 skills.
 */
class ContentSeeder extends Seeder
{
    public const TRACK_ORDER = [
        'ml-fundamentals', 'deep-learning', 'llm-genai', 'ml-coding',
        'ml-system-design', 'mlops', 'stats-experimentation', 'sql-data',
    ];

    public function run(): void
    {
        $weights = config('learning.track_weights');

        DB::transaction(function () use ($weights) {
            foreach (self::TRACK_ORDER as $position => $slug) {
                $data = require __DIR__."/content/{$slug}.php";

                $track = Track::updateOrCreate(['slug' => $data['slug']], [
                    'name' => $data['name'],
                    'description' => $data['description'],
                    'position' => $position,
                ]);

                foreach ($data['skills'] as $skillPosition => $s) {
                    $skill = Skill::updateOrCreate(['slug' => $s['slug']], [
                        'track_id' => $track->id,
                        'name' => $s['name'],
                        'summary' => $s['summary'],
                        'position' => $skillPosition,
                    ]);

                    foreach ($weights[$slug] as $role => $weight) {
                        RoleSkillWeight::updateOrCreate(
                            ['role' => $role, 'skill_id' => $skill->id],
                            ['weight' => $s['weights'][$role] ?? $weight],
                        );
                    }

                    // Lessons edited in the content studio are left alone.
                    $lesson = Lesson::firstOrNew(['skill_id' => $skill->id]);
                    if (! $lesson->exists || ($lesson->draft === null && ! $lesson->revisions()->exists())) {
                        $lesson->fill([
                            'title' => $s['lesson']['title'],
                            'minutes' => $s['lesson']['minutes'] ?? 10,
                            'blocks' => LessonBlocks::fromLegacy($s['lesson']['intuition'], $s['lesson']['key_points'], $s['lesson']['interview_angle']),
                            'published_at' => $lesson->published_at ?? now(),
                        ])->save();
                    }

                    // Replace questions only when nobody has answered them yet, to keep learner history intact.
                    $answered = Question::where('skill_id', $skill->id)
                        ->where(fn ($q) => $q->whereHas('assessmentAnswers')->orWhereHas('practiceAttempts'))
                        ->exists();
                    if ($answered) {
                        continue;
                    }

                    Question::where('skill_id', $skill->id)->delete();
                    // The extra question bank went with them, so let QuestionBankSeeder load it again.
                    AdminAction::where('action', QuestionBankSeeder::ACTION)->where('target_type', 'Skill')->where('target_id', $skill->id)->delete();
                    foreach ($s['mcq'] as [$difficulty, $prompt, $options, $answer, $explanation]) {
                        Question::create([
                            'skill_id' => $skill->id,
                            'type' => Question::MCQ,
                            'difficulty' => $difficulty,
                            'prompt' => $prompt,
                            'options' => $options,
                            'answer_index' => $answer,
                            'explanation' => $explanation,
                        ]);
                    }
                    foreach ($s['explain'] as [$difficulty, $prompt, $rubric]) {
                        Question::create([
                            'skill_id' => $skill->id,
                            'type' => Question::EXPLAIN,
                            'difficulty' => $difficulty,
                            'prompt' => $prompt,
                            'rubric' => $rubric,
                        ]);
                    }
                }
            }
        });
    }
}
