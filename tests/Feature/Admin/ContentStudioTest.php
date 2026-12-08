<?php

namespace Tests\Feature\Admin;

use App\Models\AdminAction;
use App\Models\Lesson;
use App\Models\PracticeAttempt;
use App\Models\Question;
use App\Models\RoleSkillWeight;
use App\Models\Skill;
use App\Models\Track;
use App\Models\User;
use App\Services\Content\LessonBlocks;
use App\Services\Content\VideoEmbed;
use Database\Seeders\ContentSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Http\UploadedFile;
use Illuminate\Support\Facades\Storage;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class ContentStudioTest extends TestCase
{
    use RefreshDatabase;

    private User $admin;

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed(ContentSeeder::class);
        $this->admin = User::factory()->admin()->create();
    }

    private function blocks(): array
    {
        return [
            ['id' => 'h1', 'type' => 'heading', 'level' => 2, 'text' => 'Intuition'],
            ['id' => 'm1', 'type' => 'markdown', 'text' => "Softmax: \$\\sigma(z)_i\$\n\n- one\n- two"],
            ['id' => 'c1', 'type' => 'code', 'language' => 'python', 'code' => 'print(1)', 'caption' => ''],
            ['id' => 'q1', 'type' => 'quiz', 'prompt' => 'Pick one', 'options' => ['A', '', 'B'], 'answer' => 1, 'explanation' => 'Because'],
            ['id' => 'v1', 'type' => 'video', 'url' => 'https://youtu.be/dQw4w9WgXcQ', 'caption' => ''],
            ['type' => 'callout', 'variant' => 'nonsense', 'title' => 'Tip', 'text' => 'x', 'evil' => '<script>'],
        ];
    }

    public function test_seeded_lessons_are_converted_to_published_blocks(): void
    {
        $lesson = Lesson::first();
        $this->assertTrue($lesson->isPublished());
        $this->assertSame('heading', $lesson->blocks[0]['type']);
        $this->assertSame('callout', collect($lesson->blocks)->last()['type']);
    }

    public function test_studio_pages_render(): void
    {
        $lesson = Lesson::first();
        $this->actingAs($this->admin);
        $this->get('/admin/content')->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Content/Index')
            ->where('stats.tracks', 8)->where('stats.skills', 24)->where('stats.published', 24));
        $this->get("/admin/content/lessons/{$lesson->id}")->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Content/Studio')
            ->where('lesson.status', 'published')->has('working.blocks'));
        $this->get("/admin/content/skills/{$lesson->skill_id}")->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Content/Skill')->has('questions', 4));
    }

    public function test_support_staff_cannot_edit_content(): void
    {
        $lesson = Lesson::first();
        $this->actingAs(User::factory()->support()->create());
        $this->get('/admin/content')->assertForbidden();
        $this->putJson("/admin/content/lessons/{$lesson->id}/draft", ['title' => 'x', 'minutes' => 5, 'blocks' => []])->assertForbidden();
    }

    public function test_draft_autosave_does_not_change_what_learners_see_until_published(): void
    {
        $lesson = Lesson::first();
        $before = $lesson->blocks;
        $this->actingAs($this->admin);

        $res = $this->putJson("/admin/content/lessons/{$lesson->id}/draft", ['title' => 'Better title', 'minutes' => 14, 'blocks' => $this->blocks()])
            ->assertOk()->assertJsonPath('status', 'changes');

        $saved = $res->json('blocks');
        $this->assertCount(6, $saved);
        $this->assertSame(['A', 'B'], $saved[3]['options']);
        $this->assertSame(0, $saved[3]['answer']);
        $this->assertSame('note', $saved[5]['variant']);
        $this->assertArrayNotHasKey('evil', $saved[5]);
        $this->assertNotEmpty($saved[5]['id']);

        $lesson->refresh();
        $this->assertSame($before, $lesson->blocks);
        $this->assertSame('changes', $lesson->status());

        $learner = User::factory()->onboarded()->create();
        $this->actingAs($learner)->get(route('lessons.show', $lesson->skill->slug))->assertInertia(fn (Assert $p) => $p->where('lesson.title', $lesson->title));

        $this->actingAs($this->admin)->post("/admin/content/lessons/{$lesson->id}/publish")->assertSessionHasNoErrors();
        $lesson->refresh();
        $this->assertSame('Better title', $lesson->title);
        $this->assertSame(14, $lesson->minutes);
        $this->assertNull($lesson->draft);
        $this->assertSame('published', $lesson->status());
        $this->assertSame(1, $lesson->revisions()->count());
        $this->assertTrue(AdminAction::where('action', 'content.lesson_published')->exists());

        $this->actingAs($learner)->get(route('lessons.show', $lesson->skill->slug))->assertInertia(fn (Assert $p) => $p
            ->where('lesson.title', 'Better title')->has('lesson.blocks', 6)->where('canEdit', null));
    }

    public function test_publish_rejects_empty_blocks_and_bad_embeds(): void
    {
        $lesson = Lesson::first();
        $this->actingAs($this->admin);

        $this->post("/admin/content/lessons/{$lesson->id}/publish", ['title' => 'T', 'minutes' => 5, 'blocks' => [['type' => 'markdown', 'text' => '  ']]])
            ->assertSessionHasErrors('publish');
        $this->putJson("/admin/content/lessons/{$lesson->id}/draft", ['title' => 'T', 'minutes' => 5, 'blocks' => [['type' => 'video', 'url' => 'https://evil.example/x']]])
            ->assertStatus(422);
        $this->putJson("/admin/content/lessons/{$lesson->id}/draft", ['title' => 'T', 'minutes' => 5, 'blocks' => [['type' => 'image', 'url' => 'javascript:alert(1)']]])
            ->assertStatus(422);
        $this->putJson("/admin/content/lessons/{$lesson->id}/draft", ['title' => 'T', 'minutes' => 5, 'blocks' => [['type' => 'iframe']]])
            ->assertStatus(422);
    }

    public function test_discard_and_restore_revision(): void
    {
        $lesson = Lesson::first();
        $this->actingAs($this->admin);
        $this->post("/admin/content/lessons/{$lesson->id}/publish", ['title' => 'V1', 'minutes' => 5, 'blocks' => $this->blocks()]);
        $this->post("/admin/content/lessons/{$lesson->id}/publish", ['title' => 'V2', 'minutes' => 5, 'blocks' => $this->blocks()]);
        $first = $lesson->revisions()->reorder('id')->first();

        $this->post("/admin/content/lessons/{$lesson->id}/revisions/{$first->id}/restore")->assertRedirect();
        $this->assertSame('V1', $lesson->fresh()->draft['title']);
        $this->assertSame('V2', $lesson->fresh()->title);

        $this->delete("/admin/content/lessons/{$lesson->id}/draft")->assertRedirect();
        $this->assertNull($lesson->fresh()->draft);
    }

    public function test_create_track_and_skill_then_manage_questions(): void
    {
        $this->actingAs($this->admin);
        $this->post('/admin/content/tracks', ['name' => 'Recommender systems', 'description' => 'Ranking and retrieval.'])->assertSessionHasNoErrors();
        $track = Track::where('slug', 'recommender-systems')->firstOrFail();

        $this->post('/admin/content/skills', ['track_id' => $track->id, 'name' => 'Two-tower models', 'summary' => 'Retrieval at scale.', 'weights' => ['ml_engineer' => 4]])
            ->assertSessionHasNoErrors()->assertRedirect();
        $skill = Skill::where('slug', 'two-tower-models')->firstOrFail();
        $this->assertSame('empty', $skill->lesson->status());
        $this->assertSame(4, RoleSkillWeight::where('skill_id', $skill->id)->where('role', 'ml_engineer')->value('weight'));
        $this->assertSame(0, RoleSkillWeight::where('skill_id', $skill->id)->where('role', 'data_scientist')->value('weight'));

        // An unpublished lesson shows a placeholder, not a 404.
        $this->actingAs(User::factory()->onboarded()->create())->get(route('lessons.show', $skill->slug))
            ->assertOk()->assertInertia(fn (Assert $p) => $p->where('lesson.published', false));

        $this->actingAs($this->admin);
        $this->post("/admin/content/skills/{$skill->id}/questions", ['type' => 'mcq', 'difficulty' => 2, 'prompt' => 'Q?', 'options' => ['', 'Right', 'Wrong'], 'answer_index' => 1])
            ->assertSessionHasNoErrors();
        $q = Question::where('skill_id', $skill->id)->firstOrFail();
        $this->assertSame(['Right', 'Wrong'], $q->options);
        $this->assertSame(0, $q->answer_index);

        $this->post("/admin/content/skills/{$skill->id}/questions", ['type' => 'mcq', 'difficulty' => 2, 'prompt' => 'Q?', 'options' => ['Only one']])
            ->assertSessionHasErrors('options');
        $this->post("/admin/content/skills/{$skill->id}/questions", ['type' => 'explain', 'difficulty' => 1, 'prompt' => 'Explain', 'rubric' => ['a']])
            ->assertSessionHasErrors('rubric');
        $this->post("/admin/content/skills/{$skill->id}/questions", ['type' => 'explain', 'difficulty' => 1, 'prompt' => 'Explain', 'rubric' => ['a', 'b']])
            ->assertSessionHasNoErrors();

        $this->patch("/admin/content/questions/{$q->id}", ['type' => 'mcq', 'difficulty' => 3, 'prompt' => 'Edited', 'options' => ['X', 'Y'], 'answer_index' => 1])->assertSessionHasNoErrors();
        $this->assertSame('Edited', $q->fresh()->prompt);

        $this->delete("/admin/content/questions/{$q->id}")->assertSessionHasNoErrors();
        $this->assertNull($q->fresh());

        $this->delete("/admin/content/tracks/{$track->id}")->assertSessionHas('error');
        $this->delete("/admin/content/skills/{$skill->id}")->assertRedirect(route('admin.content.index'));
        $this->delete("/admin/content/tracks/{$track->id}")->assertSessionHas('status');
    }

    public function test_answered_questions_and_skills_with_progress_are_protected(): void
    {
        $learner = User::factory()->onboarded()->create();
        $q = Question::where('type', 'mcq')->first();
        PracticeAttempt::create(['user_id' => $learner->id, 'question_id' => $q->id, 'source' => 'practice', 'answer' => 'A', 'score' => 100]);

        $this->actingAs($this->admin);
        $this->delete("/admin/content/questions/{$q->id}")->assertSessionHas('error');
        $this->delete("/admin/content/skills/{$q->skill_id}")->assertSessionHas('error');
        $this->assertNotNull($q->fresh());
    }

    public function test_reorder_skills_and_tracks(): void
    {
        $this->actingAs($this->admin);
        $track = Track::orderBy('position')->first();
        [$a, $b] = $track->skills()->get()->all();
        $this->post("/admin/content/skills/{$b->id}/move", ['direction' => 'up'])->assertRedirect();
        $this->assertSame($b->id, $track->skills()->first()->id);

        $this->post("/admin/content/tracks/{$track->id}/move", ['direction' => 'down'])->assertRedirect();
        $this->assertNotSame($track->id, Track::orderBy('position')->first()->id);
    }

    public function test_image_upload_is_served_and_validated(): void
    {
        Storage::fake('local');
        $this->actingAs($this->admin);

        $url = $this->post('/admin/content/uploads', ['image' => UploadedFile::fake()->image('diagram.png', 40, 40)])->assertOk()->json('url');
        $this->assertStringStartsWith('/content-assets/', $url);
        $this->get($url)->assertOk()->assertHeader('X-Content-Type-Options', 'nosniff');

        $this->postJson('/admin/content/uploads', ['image' => UploadedFile::fake()->create('x.svg', 1, 'image/svg+xml')])->assertStatus(422);
        $this->get('/content-assets/..%2F..%2F.env')->assertNotFound();
    }

    public function test_video_embed_parsing(): void
    {
        $this->assertSame('https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ', VideoEmbed::parse('https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10'));
        $this->assertSame('https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ', VideoEmbed::parse('https://youtu.be/dQw4w9WgXcQ'));
        $this->assertSame('https://player.vimeo.com/video/76979871', VideoEmbed::parse('https://vimeo.com/76979871'));
        $this->assertNull(VideoEmbed::parse('http://youtu.be/dQw4w9WgXcQ'));
        $this->assertNull(VideoEmbed::parse('https://example.com/watch?v=dQw4w9WgXcQ'));
    }

    public function test_reseeding_keeps_studio_edits(): void
    {
        $lesson = Lesson::first();
        $this->actingAs($this->admin)->post("/admin/content/lessons/{$lesson->id}/publish", ['title' => 'Mine', 'minutes' => 5, 'blocks' => $this->blocks()]);

        $this->seed(ContentSeeder::class);
        $this->assertSame('Mine', $lesson->fresh()->title);
        $this->assertSame(1, LessonBlocks::estimateMinutes([['type' => 'markdown', 'text' => 'short']]));
    }
}
