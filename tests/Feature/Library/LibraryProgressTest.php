<?php

namespace Tests\Feature\Library;

use App\Models\User;
use App\Services\Learning\ActivityService;
use App\Services\Library\Builder;
use App\Services\Library\Library;
use App\Services\Library\LibraryIndex;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Facades\File;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class LibraryProgressTest extends TestCase
{
    use RefreshDatabase;

    private string $public;

    protected function setUp(): void
    {
        parent::setUp();
        $this->withoutVite();
        config(['library.source' => base_path('tests/Fixtures/library'), 'app.url' => 'https://example.test']);
        $this->public = sys_get_temp_dir().'/library-progress-'.uniqid();
        File::ensureDirectoryExists($this->public);
        $this->app->instance(Builder::class, new Builder(app(Library::class), $this->public));
    }

    protected function tearDown(): void
    {
        File::deleteDirectory($this->public);
        parent::tearDown();
    }

    public function test_build_writes_a_manifest_and_the_progress_script(): void
    {
        $this->artisan('library:build')->assertSuccessful();

        $manifest = json_decode(file_get_contents("{$this->public}/library/manifest.json"), true);
        $this->assertContains(['section' => 'concepts', 'slug' => 'gradient-descent', 'title' => 'Gradient descent explained', 'track' => 'ml-fundamentals'], $manifest);
        $this->assertNotEmpty(glob("{$this->public}/library/assets/library-*.js"));

        $html = file_get_contents("{$this->public}/library/concepts/gradient-descent/index.html");
        $this->assertMatchesRegularExpression('#<script src="/library/assets/library-[0-9a-f]+\.js" defer></script>#', $html);
        $this->assertStringContainsString('data-page="concepts/gradient-descent"', $html);
        $this->assertStringContainsString('data-key="concepts/gradient-descent"', file_get_contents("{$this->public}/library/concepts/index.html"));

        $this->assertTrue(app(LibraryIndex::class)->has('concepts/gradient-descent'));
    }

    public function test_signed_in_visitors_get_the_readable_hint_cookie(): void
    {
        $user = User::factory()->create();

        $this->actingAs($user)->get('/my-library')->assertOk()->assertPlainCookie('cm_in', '1');

        $this->app['auth']->forgetGuards();
        $this->flushSession();
        $this->withUnencryptedCookie('cm_in', '1')->get('/')->assertCookieExpired('cm_in');
    }

    public function test_reading_a_page_is_recorded_once_and_counts_as_activity(): void
    {
        $user = User::factory()->create();

        $this->actingAs($user)->postJson('/my-library/reads', ['page' => 'concepts/gradient-descent'])->assertOk()->assertJson(['read' => true]);
        $this->actingAs($user)->postJson('/my-library/reads', ['page' => 'concepts/gradient-descent'])->assertOk();
        $this->actingAs($user)->postJson('/my-library/reads', ['page' => 'concepts/not-a-page'])->assertStatus(422);

        $this->assertSame(1, DB::table('library_reads')->where('user_id', $user->id)->count());
        $this->actingAs($user)->getJson('/my-library/reads')->assertExactJson(['reads' => ['concepts/gradient-descent']]);
        $this->assertSame(1, app(ActivityService::class)->forUser($user)['today']);

        $this->actingAs($user)->get('/my-library')->assertInertia(fn (Assert $p) => $p
            ->component('Library/Progress')
            ->where('totals.read', 1)
            ->where('totals.total', 2)
            ->where('sections.0.key', 'concepts')
            ->where('sections.0.pages.0.read', true)
            ->where('recent.0.key', 'concepts/gradient-descent'));
    }

    public function test_guests_cannot_record_reads(): void
    {
        $this->postJson('/my-library/reads', ['page' => 'concepts/gradient-descent'])->assertUnauthorized();
        $this->getJson('/my-library/reads')->assertUnauthorized();
    }

    public function test_related_reading_matches_the_lesson_track_and_words(): void
    {
        $related = app(LibraryIndex::class)->relatedTo('ml-fundamentals', 'Gradient descent');

        $this->assertSame('/library/concepts/gradient-descent/', $related->first()['url']);
        $this->assertTrue(app(LibraryIndex::class)->relatedTo('llm-genai', 'Gradient descent')->every(fn ($e) => $e['url'] !== '/library/concepts/gradient-descent/'));
    }
}
