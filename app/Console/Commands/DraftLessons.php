<?php

namespace App\Console\Commands;

use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\LessonRevision;
use App\Models\Skill;
use App\Services\Ai\AiClient;
use App\Services\Ai\AiRateLimited;
use App\Services\Ai\OpenAiCompatibleClient;
use App\Services\Content\ContentDrafter;
use App\Services\Content\LessonBlocks;
use Illuminate\Console\Command;
use Illuminate\Support\Facades\Cache;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Sleep;
use Illuminate\Support\Str;
use RuntimeException;

/**
 * Drafts lessons with AI for an admin to review in the studio. Each lesson is drafted, reviewed
 * by a second strict pass, and revised once if the review found problems; whatever the reviewer
 * still flags is left on the draft as notes. A draft someone is already working on is never
 * overwritten. By default nothing is published; with --publish-clean a draft that the final
 * review passes with no notes (and that is longer than the lesson it replaces) goes live, and
 * flagged ones stay as drafts for an admin.
 *
 * Built for free-tier rate limits: it pauses between lessons, backs off for minutes on a 429,
 * can use its own model (limits are per model, so the live tutor keeps its quota), stops
 * cleanly with exit code 3 once the daily quota is spent, and is resumable. Lessons that
 * already have a draft are skipped, so re-running the command carries on with the rest.
 */
class DraftLessons extends Command
{
    protected $signature = 'content:draft-lessons
        {--skill=* : Skill slugs to draft (default: every skill whose lesson is thin)}
        {--min-words= : A published lesson shorter than this counts as thin (default: content.min_words)}
        {--limit=10 : Draft at most this many lessons in one run}
        {--no-review : Skip the review and revise passes}
        {--pause=20 : Seconds to wait between lessons, to stay under the provider rate limit}
        {--model= : Use this model instead of AI_MODEL, so the live features keep their own quota (a comma-separated list picks the first one the provider offers)}
        {--max-tokens= : Cap on tokens per lesson draft (default: ai.content.max_tokens)}
        {--reasoning-effort= : For reasoning models: low keeps thinking short so the answer fits in the token cap}
        {--publish-clean : Publish drafts the final review passes with no notes}
        {--max-minutes=0 : Stop starting new lessons after this many minutes (0: no limit)}
        {--daily-tokens=0 : Most tokens this job may use in any 24 hours, its share of the model quota (0: no limit)}
        {--dry-run : List what would be drafted without calling the model}';

    protected $description = 'Draft thin lessons with AI into the content studio; optionally publish the ones review passes';

    public const QUOTA_SPENT = 3;

    /** Rough cost of one lesson (draft, review, revise, review), checked against --daily-tokens before starting one. */
    public const LESSON_TOKENS = 25000;

    public function handle(AiClient $ai): int
    {
        if (filled($this->option('model')) && $ai instanceof OpenAiCompatibleClient) {
            $model = $this->pickModel($ai, (string) $this->option('model'));
            if ($model === null) {
                $this->error('None of these models is offered by the provider: '.$this->option('model'));

                return self::FAILURE;
            }
            $ai = $ai->withModel($model, stream: false, reasoningEffort: $this->option('reasoning-effort') ?: null);
        }
        $drafter = (new ContentDrafter($ai))
            ->withBackoff([10, 30, 60, 120])
            ->withMaxTokens((int) $this->option('max-tokens') ?: null);
        $started = time();
        $maxMinutes = (int) $this->option('max-minutes');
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

        if ($ai instanceof OpenAiCompatibleClient) {
            $this->line('Model: '.$ai->model());
        }

        $failed = 0;
        $published = 0;
        $flagged = 0;
        $limitedInARow = 0;
        $done = 0;
        foreach ($skills->values() as $n => $skill) {
            if ($maxMinutes > 0 && time() - $started >= $maxMinutes * 60) {
                $this->line("Time budget of {$maxMinutes} min used; the rest wait for the next run.");
                break;
            }
            if ($budget = (int) $this->option('daily-tokens')) {
                $spent = $this->tokensInLastDay($ai);
                if ($spent + self::LESSON_TOKENS > $budget) {
                    $this->summary($done, $published, $flagged, $failed);
                    $this->warn("Stopping: this job used {$spent} of its {$budget} tokens in the last 24 hours. The next run carries on.");

                    return self::QUOTA_SPENT;
                }
            }
            if ($n > 0) {
                Sleep::for((int) $this->option('pause'))->seconds();
            }
            $tokensBefore = $ai instanceof OpenAiCompatibleClient ? $ai->tokensUsed() : 0;
            $this->line("Drafting <info>{$skill->slug}</info>…");
            try {
                $draft = $drafter->draftLesson($skill);
                $notes = [];
                if (! $this->option('no-review')) {
                    $notes = $this->review($drafter, $skill, $draft);
                    // Revise while the reviewer still finds real errors, at most twice.
                    for ($round = 0; $round < 2 && self::major($notes) && ! self::unreviewed($notes); $round++) {
                        $this->line('  review found '.count(self::major($notes)).' major and '.(count($notes) - count(self::major($notes))).' minor issue(s); revising');
                        $draft = $drafter->reviseLesson($skill, $draft['title'], $draft['blocks'], $notes);
                        $notes = $this->review($drafter, $skill, $draft);
                    }
                }
            } catch (AiRateLimited $e) {
                $this->recordTokens($ai, $tokensBefore);
                $failed++;
                $this->warn('  skipped: rate limited'.($e->detail ? " ({$e->detail})" : ''));
                if ($e->quotaSpent() || ++$limitedInARow >= 2) {
                    $this->summary($done, $published, $flagged, $failed);
                    $this->warn('Stopping: the provider quota is spent for now. Run the same command later to carry on.');

                    return self::QUOTA_SPENT;
                }

                continue;
            } catch (RuntimeException $e) {
                $this->recordTokens($ai, $tokensBefore);
                $failed++;
                $this->warn("  skipped: {$e->getMessage()}");

                continue;
            }
            $this->recordTokens($ai, $tokensBefore);
            $limitedInARow = 0;
            $done++;

            $lesson = $skill->lesson ?? Lesson::create(['skill_id' => $skill->id, 'title' => $skill->name, 'minutes' => 1, 'blocks' => []]);
            $lesson->forceFill([
                'draft' => $draft + ['source' => 'ai'] + ($notes ? ['review_notes' => $notes] : []),
                'draft_updated_at' => now(),
            ])->save();
            AdminAction::record('content.lesson_ai_drafted', $lesson, ['skill' => $skill->slug, 'blocks' => count($draft['blocks']), 'open_notes' => count($notes), 'via' => 'command']);
            $this->line('  saved as a draft: '.count($draft['blocks']).' blocks, '.$draft['minutes'].' min'.($notes ? ', '.count($notes).' note(s) for the reviewer' : ''));

            if ($this->option('publish-clean')) {
                $why = $this->publishBlocker($lesson, $notes, $draft);
                if ($why) {
                    $flagged++;
                    $this->line("  left as a draft: {$why}");
                } else {
                    $this->publish($lesson, $notes);
                    $published++;
                    $this->line('  <info>published</info> ('.self::words($lesson).' words)');
                }
            }
        }

        $this->summary($done, $published, $flagged, $failed);

        return $failed > 0 && $done === 0 ? self::FAILURE : self::SUCCESS;
    }

    /**
     * The review's notes. A reply that can't be read (a rate limit aside) doesn't throw the draft
     * away: it is kept with a note saying it still needs a review, so it is never auto-published.
     */
    private function review(ContentDrafter $drafter, Skill $skill, array $draft): array
    {
        try {
            return $drafter->reviewLesson($skill, $draft['title'], $draft['blocks']);
        } catch (AiRateLimited $e) {
            throw $e;
        } catch (RuntimeException $e) {
            $this->line('  the review could not be read; keeping the draft for a person to review');

            return [['quote' => '', 'problem' => Str::limit('The automatic review could not be completed: '.$e->getMessage(), 500), 'fix' => 'Review this lesson by hand before publishing.', 'unreviewed' => true]];
        }
    }

    /** Notes that would teach something wrong; only these keep a draft from going live. */
    private static function major(array $notes): array
    {
        return array_values(array_filter($notes, fn ($n) => ($n['severity'] ?? 'major') !== 'minor'));
    }

    private static function unreviewed(array $notes): bool
    {
        return (bool) ($notes[0]['unreviewed'] ?? false);
    }

    private function ledgerKey(AiClient $ai): string
    {
        return 'content:draft-lessons:tokens:'.($ai instanceof OpenAiCompatibleClient ? $ai->model() : 'default');
    }

    /** Tokens this job used in the last 24 hours (the provider's daily limits are a rolling window). */
    private function tokensInLastDay(AiClient $ai): int
    {
        $since = now()->getTimestamp() - 86400;

        return (int) collect(Cache::get($this->ledgerKey($ai), []))->filter(fn ($e) => $e[0] >= $since)->sum(fn ($e) => $e[1]);
    }

    private function recordTokens(AiClient $ai, int $before): void
    {
        if (! $ai instanceof OpenAiCompatibleClient || ($used = $ai->tokensUsed() - $before) <= 0) {
            return;
        }
        $since = now()->getTimestamp() - 86400;
        $ledger = collect(Cache::get($this->ledgerKey($ai), []))->filter(fn ($e) => $e[0] >= $since)->values()->all();
        $ledger[] = [now()->getTimestamp(), $used];
        Cache::put($this->ledgerKey($ai), $ledger, 86400 * 2);
        $this->line("  used {$used} tokens");
    }

    private function pickModel(OpenAiCompatibleClient $ai, string $wanted): ?string
    {
        $choices = array_values(array_filter(array_map('trim', explode(',', $wanted))));
        if (count($choices) === 1 || $this->option('dry-run')) {
            return $choices[0] ?? null;
        }
        $offered = $ai->availableModels();
        if ($offered === []) {
            return $choices[0];
        }
        $this->line('Models offered: '.implode(', ', $offered));
        foreach ($choices as $choice) {
            if (in_array($choice, $offered, true)) {
                return $choice;
            }
        }

        return null;
    }

    private function summary(int $done, int $published, int $flagged, int $failed): void
    {
        $this->info("Drafted {$done}, published {$published}, left {$flagged} for review, skipped {$failed}."
            .($flagged ? ' Review the flagged drafts in Admin > Content.' : '')
            .($failed ? ' Run the same command again to retry the skipped ones.' : ''));
    }

    /** Why this draft should wait for a person instead of going live, or null when it is clean. */
    private function publishBlocker(Lesson $lesson, array $notes, array $draft): ?string
    {
        if ($this->option('no-review')) {
            return 'it was not reviewed';
        }
        if ($major = self::major($notes)) {
            return count($major).' review note(s) to check';
        }
        if ($problems = LessonBlocks::publishProblems($draft['blocks'])) {
            return $problems[0];
        }
        $before = $lesson->published_at ? self::words($lesson) : 0;
        $after = self::words(new Lesson(['blocks' => $draft['blocks']]));
        if ($after <= $before) {
            return "it is not longer than the live lesson ({$after} vs {$before} words)";
        }

        return null;
    }

    private function publish(Lesson $lesson, array $minorNotes = []): void
    {
        $draft = $lesson->draft;
        DB::transaction(function () use ($lesson, $draft) {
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
                'user_id' => null,
                'title' => $draft['title'],
                'minutes' => $draft['minutes'],
                'blocks' => $draft['blocks'],
                'created_at' => now(),
            ]);
        });
        // Minor suggestions are kept in the log, since the published lesson has no draft to hold them.
        AdminAction::record('content.lesson_published', $lesson, ['skill' => $lesson->skill->slug, 'blocks' => count($draft['blocks']), 'via' => 'command', 'source' => 'ai', 'minor_notes' => $minorNotes ?: null]);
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
