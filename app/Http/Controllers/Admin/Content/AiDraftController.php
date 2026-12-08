<?php

namespace App\Http\Controllers\Admin\Content;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\Skill;
use App\Services\Ai\AiRateLimited;
use App\Services\Content\ContentDrafter;
use App\Services\Content\LessonBlocks;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Cache;
use RuntimeException;

/**
 * AI help in the content studio. Each endpoint makes one model call and returns JSON; nothing is
 * published. A lesson draft lands in the editor (which autosaves it as the lesson's draft);
 * question suggestions are only added when the admin accepts them.
 */
class AiDraftController extends Controller
{
    /** Resolved per request (not injected once) so a changed AI binding is always picked up. */
    private function drafter(): ContentDrafter
    {
        return app(ContentDrafter::class);
    }

    public function lesson(Request $request, Lesson $lesson): JsonResponse
    {
        $data = $request->validate(['guidance' => ['nullable', 'string', 'max:1500']]);

        return $this->guarded($request, function () use ($lesson, $data) {
            $draft = $this->drafter()->draftLesson($lesson->skill, $data['guidance'] ?? null);
            AdminAction::record('content.lesson_ai_drafted', $lesson, ['skill' => $lesson->skill->slug, 'blocks' => count($draft['blocks'])]);

            return $draft;
        });
    }

    public function review(Request $request, Lesson $lesson): JsonResponse
    {
        $data = $request->validate(['title' => ['required', 'string', 'max:255'], 'blocks' => ['present']]);
        $blocks = LessonBlocks::clean($data['blocks']);

        return $this->guarded($request, fn () => ['issues' => $this->drafter()->reviewLesson($lesson->skill, $data['title'], $blocks)]);
    }

    public function questions(Request $request, Skill $skill): JsonResponse
    {
        $data = $request->validate([
            'count' => ['nullable', 'integer', 'min:1', 'max:10'],
            'guidance' => ['nullable', 'string', 'max:800'],
        ]);

        return $this->guarded($request, fn () => ['questions' => $this->drafter()->suggestQuestions($skill, $data['count'] ?? 5, $data['guidance'] ?? null)]);
    }

    private function guarded(Request $request, callable $work): JsonResponse
    {
        if (! $this->drafter()->enabled()) {
            return response()->json(['message' => 'AI drafting needs a model. Set AI_BASE_URL, AI_API_KEY and AI_MODEL on the server.'], 503);
        }
        $key = 'ai-content:'.$request->user()->id.':'.now()->toDateString();
        $used = (int) Cache::get($key, 0);
        if ($used >= (int) config('ai.content.daily_limit')) {
            return response()->json(['message' => 'You have used today\'s AI drafting allowance. It resets tomorrow.'], 429);
        }
        Cache::put($key, $used + 1, now()->endOfDay());

        try {
            return response()->json($work());
        } catch (AiRateLimited $e) {
            Cache::decrement($key); // a refused call doesn't count against the allowance

            return response()->json(['message' => "The AI provider's rate limit was hit (free tiers allow only a few requests a minute). Try again in about {$e->retryAfter} seconds."], 429);
        } catch (RuntimeException $e) {
            return response()->json(['message' => $e->getMessage()], 502);
        }
    }
}
