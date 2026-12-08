<?php

namespace App\Console\Commands;

use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\Skill;
use App\Services\Content\ContentDrafter;
use App\Services\Content\LessonBlocks;
use Illuminate\Console\Command;
use Illuminate\Support\Sleep;
use RuntimeException;

/**
 * Drafts lessons with AI for an admin to review in the studio. Each lesson is drafted, reviewed
 * by a second strict pass, and revised once if the review found problems; whatever the reviewer
 * still flags is left on the draft as notes. Nothing is published, and a draft someone is
 * already working on is never overwritten.
 *
 * Built for free-tier rate limits: it pauses between lessons, backs off for minutes on a 429,
 * and is resumable. Lessons that already have a draft are skipped, so re-running the same
 * command after an interruption carries on with the ones that are left.
 */
class DraftLessons extends Command
{
    protected $signature = 'content:draft-lessons
        {--skill=* : Skill slugs to draft (default: every skill whose lesson is thin)}
        {--min-words= : A published lesson shorter than this counts as thin (default: content.min_words)}
        {--limit=10 : Draft at most this many lessons in one run}
        {--no-review : Skip the review and revise passes}
        {--pause=20 : Seconds to wait between lessons, to stay under the provider rate limit}
        {--dry-run : List what would be drafted without calling the model}';

    protected $description = 'Draft thin lessons with AI into the content studio for review (never publishes)';

    public function handle(ContentDrafter $drafter): int
    {
        $drafter->withBackoff([10, 30, 60, 120]);
        $minWords = (int) ($this->option('min-words') ?: config('learning.content.min_words', 500));
        $slugs = (array) $this->option('skill');

        $skills = Skill::with(['track', 'lesson'])
            ->when($slugs, fn ($q) => $q->whereIn('slug', $slugs))
            ->orderBy('track_id')->orderBy('position')->get()
            ->filter(function (Skill $s) use ($slugs, $minWords) {
                if ($s->lesson?->draft) {
                    return false; // someone has unpublished work here
                }

                return $slugs !== [] || self::words($s->lesson) < $minWords;
            })
            ->take(max(1, (int) $this->option('limit')));

        if ($skills->isEmpty()) {
            $this->info('Nothing to draft: every matching lesson is long enough or already has a draft.');

            return self::SUCCESS;
        }

        $this->table(['Skill', 'Track', 'Words now'], $skills->map(fn ($s) => [$s->slug, $s->track->name, self::words($s->lesson)]));
        if ($this->option('dry-run')) {
            return self::SUCCESS;
        }
        if (! $drafter->enabled()) {
            $this->error('AI drafting needs a model. Set AI_BASE_URL, AI_API_KEY and AI_MODEL.');

            return self::FAILURE;
        }

        $failed = 0;
        foreach ($skills->values() as $n => $skill) {
            if ($n > 0) {
                Sleep::for((int) $this->option('pause'))->seconds();
            }
            $this->line("Drafting <info>{$skill->slug}</info>…");
            try {
                $draft = $drafter->draftLesson($skill);
                $notes = [];
                if (! $this->option('no-review')) {
                    $notes = $drafter->reviewLesson($skill, $draft['title'], $draft['blocks']);
                    if ($notes) {
                        $this->line('  review found '.count($notes).' issue(s); revising');
                        $draft = $drafter->reviseLesson($skill, $draft['title'], $draft['blocks'], $notes);
                        $notes = $drafter->reviewLesson($skill, $draft['title'], $draft['blocks']);
                    }
                }
            } catch (RuntimeException $e) {
                $failed++;
                $this->warn("  skipped: {$e->getMessage()}");

                continue;
            }

            $lesson = $skill->lesson ?? Lesson::create(['skill_id' => $skill->id, 'title' => $skill->name, 'minutes' => 1, 'blocks' => []]);
            $lesson->forceFill([
                'draft' => $draft + ['source' => 'ai'] + ($notes ? ['review_notes' => $notes] : []),
                'draft_updated_at' => now(),
            ])->save();
            AdminAction::record('content.lesson_ai_drafted', $lesson, ['skill' => $skill->slug, 'blocks' => count($draft['blocks']), 'open_notes' => count($notes), 'via' => 'command']);
            $this->line('  saved as a draft: '.count($draft['blocks']).' blocks, '.$draft['minutes'].' min'.($notes ? ', '.count($notes).' note(s) for the reviewer' : ''));
        }

        $this->info('Done. Review and publish the drafts in Admin > Content.'.($failed ? " {$failed} skipped: run the same command again to retry them." : ''));

        return $failed === $skills->count() ? self::FAILURE : self::SUCCESS;
    }

    public static function words(?Lesson $lesson): int
    {
        $words = 0;
        foreach ($lesson?->blocks ?? [] as $b) {
            foreach (['text', 'title', 'problem', 'solution', 'prompt', 'explanation', 'code'] as $k) {
                $words += str_word_count($b[$k] ?? '');
            }
        }

        return $words;
    }
}
