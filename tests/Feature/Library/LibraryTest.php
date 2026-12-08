<?php

namespace Tests\Feature\Library;

use App\Models\LibraryPage;
use App\Models\User;
use App\Services\Library\Builder;
use App\Services\Library\Generator;
use App\Services\Library\Library;
use App\Services\Library\Page;
use App\Services\Library\Prompts;
use App\Services\Library\QuotaExhausted;
use App\Services\Library\ThrottledClient;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Support\Facades\File;
use Illuminate\Support\Facades\Http;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class LibraryTest extends TestCase
{
    use RefreshDatabase;

    private string $public;

    protected function setUp(): void
    {
        parent::setUp();
        $this->withoutVite();
        config(['library.source' => base_path('tests/Fixtures/library'), 'app.url' => 'https://example.test']);
        $this->public = sys_get_temp_dir().'/library-test-'.uniqid();
        File::ensureDirectoryExists($this->public);
        $this->app->instance(Builder::class, new Builder(app(Library::class), $this->public));
    }

    protected function tearDown(): void
    {
        File::deleteDirectory($this->public);
        parent::tearDown();
    }

    public function test_page_parses_front_matter_summary_and_faqs(): void
    {
        $page = app(Library::class)->filePages()->get('concepts/gradient-descent');

        $this->assertSame('Gradient descent explained', $page->title);
        $this->assertSame('ml-fundamentals', $page->track);
        $this->assertSame('Gradient descent minimises a loss by repeatedly stepping against its gradient.', $page->summary());
        $this->assertCount(2, $page->faqs());
        $this->assertSame('Why can a large learning rate diverge?', $page->faqs()[0]['q']);
        $this->assertTrue($page->indexable());

        $round = Page::fromMarkdown('concepts', 'gradient-descent', $page->toMarkdown());
        $this->assertSame($page->body, $round->body);
        $this->assertSame($page->related, $round->related);
    }

    public function test_build_writes_static_pages_with_seo_tags_and_sitemap(): void
    {
        $this->artisan('library:build')->assertSuccessful();

        $html = file_get_contents("{$this->public}/library/concepts/gradient-descent/index.html");
        $this->assertStringContainsString('<title>Gradient descent explained | ', $html);
        $this->assertStringContainsString('<link rel="canonical" href="https://example.test/library/concepts/gradient-descent/">', $html);
        $this->assertStringContainsString('<meta property="og:title"', $html);
        $this->assertStringContainsString('"@type":"FAQPage"', $html);
        $this->assertStringContainsString('"@type":"BreadcrumbList"', $html);
        $this->assertStringContainsString('"@type":"TechArticle"', $html);
        $this->assertStringContainsString('<h2 id="how-it-works">', $html);
        $this->assertStringContainsString('<table>', $html);
        $this->assertStringContainsString('&lt;script&gt;', $html);
        $this->assertStringNotContainsString('<script> escaped', $html);
        // Links to pages that exist stay; links to missing pages become plain text.
        $this->assertStringContainsString('href="/library/glossary/learning-rate/"', $html);
        $this->assertStringNotContainsString('/library/concepts/nope/', $html);
        $this->assertStringContainsString('https://example.test/register?from=library', $html);
        $this->assertStringNotContainsString('noindex', $html);

        // Flagged pages build but stay out of search and the sitemap.
        $flagged = file_get_contents("{$this->public}/library/glossary/learning-rate/index.html");
        $this->assertStringContainsString('<meta name="robots" content="noindex, follow">', $flagged);

        $this->assertFileExists("{$this->public}/library/index.html");
        $this->assertFileExists("{$this->public}/library/concepts/index.html");
        $this->assertFileExists("{$this->public}/library/.htaccess");
        $this->assertNotEmpty(glob("{$this->public}/library/assets/library-*.css"));

        $sitemap = file_get_contents("{$this->public}/sitemap.xml");
        $this->assertStringContainsString('<loc>https://example.test/library/concepts/gradient-descent/</loc><lastmod>2026-12-08</lastmod>', $sitemap);
        $this->assertStringContainsString('<loc>https://example.test/library/glossary/</loc>', $sitemap);
        $this->assertStringNotContainsString('learning-rate', $sitemap);
    }

    public function test_admin_can_create_publish_and_unpublish_a_page(): void
    {
        $admin = User::factory()->admin()->create();
        $this->actingAs($admin)->get(route('admin.library.index'))
            ->assertInertia(fn (Assert $p) => $p->component('Admin/Library/Index')->has('sections', 6));

        $this->actingAs($admin)->post(route('admin.library.store'), [
            'section' => 'concepts',
            'title' => 'KV cache explained',
            'description' => 'Why transformers cache keys and values during decoding, what it costs in memory and how it speeds up generation.',
            'track' => 'llm-genai',
            'body' => "The KV cache stores past keys and values so each new token only computes attention for itself.\n\n## How it works\n\n".str_repeat('Memory grows linearly with sequence length. ', 10),
        ])->assertRedirect();

        $page = LibraryPage::firstOrFail();
        $this->assertSame('kv-cache-explained', $page->slug);
        $this->assertNull($page->published_at);
        $this->assertFileDoesNotExist("{$this->public}/library/concepts/kv-cache-explained/index.html");

        $this->actingAs($admin)->post(route('admin.library.publish', $page))->assertSessionHas('status');
        $this->assertFileExists("{$this->public}/library/concepts/kv-cache-explained/index.html");
        $this->assertStringContainsString('kv-cache-explained', file_get_contents("{$this->public}/sitemap.xml"));
        $this->assertStringContainsString('KV cache explained', file_get_contents("{$this->public}/library/concepts/index.html"));

        // A full rebuild keeps published admin pages.
        $this->artisan('library:build')->assertSuccessful();
        $this->assertFileExists("{$this->public}/library/concepts/kv-cache-explained/index.html");

        $this->actingAs($admin)->post(route('admin.library.unpublish', $page));
        $this->assertFileDoesNotExist("{$this->public}/library/concepts/kv-cache-explained/index.html");
        $this->assertStringNotContainsString('kv-cache-explained', file_get_contents("{$this->public}/sitemap.xml"));
    }

    public function test_admin_cannot_reuse_a_built_in_address(): void
    {
        $admin = User::factory()->admin()->create();
        $this->actingAs($admin)->post(route('admin.library.store'), [
            'section' => 'concepts',
            'slug' => 'gradient-descent',
            'title' => 'Gradient descent',
            'description' => str_repeat('A long enough description. ', 3),
            'body' => str_repeat('Body text. ', 40),
        ])->assertSessionHasErrors('slug');
    }

    public function test_learners_cannot_manage_the_library(): void
    {
        $this->actingAs(User::factory()->create())->get(route('admin.library.index'))->assertForbidden();
    }

    public function test_generator_parses_reply_and_flags_problems(): void
    {
        $generator = new Generator(new ThrottledClient('', '', ''), app(Library::class));
        $topic = ['section' => 'glossary', 'slug' => 'x', 'title' => 'X'];
        $section = config('library.sections.glossary');

        $good = 'DESCRIPTION: '.str_repeat('a', 150)."\n===\n".'Definition. '.str_repeat('word ', 320)."\n\n## Explanation\nText\n\n## Example\nText\n\n## Related terms\n- a";
        [$description, $body, $problems] = $generator->parse($good, $topic, $section);
        $this->assertSame(150, strlen($description));
        $this->assertStringStartsWith('Definition.', $body);
        $this->assertSame([], $problems);

        [, , $problems] = $generator->parse("# Title\nShort body with \\frac{a}{b}", $topic, $section);
        $this->assertGreaterThanOrEqual(3, count($problems));
    }

    public function test_every_section_has_a_draft_prompt(): void
    {
        foreach (config('library.sections') as $key => $section) {
            $messages = Prompts::draft(
                ['section' => $key, 'slug' => 'x', 'title' => 'X', 'track' => 'ml-fundamentals'],
                $section,
                [['title' => 'Y', 'path' => '/library/concepts/y/']],
            );
            $this->assertStringContainsString('DESCRIPTION:', $messages[1]['content']);
            $this->assertStringNotContainsString('{faqs', $messages[1]['content']);
        }
    }

    public function test_long_descriptions_are_trimmed_in_code(): void
    {
        $long = 'Learn how attention works. '.str_repeat('Queries, keys and values explained with worked examples ', 5);
        $fitted = Generator::fitDescription($long);
        $this->assertLessThanOrEqual(160, mb_strlen($fitted));
        $this->assertStringStartsWith('Learn how attention works.', $fitted);
        $this->assertSame('Short one.', Generator::fitDescription('Short one.'));
    }

    public function test_rate_limit_durations_parse(): void
    {
        $this->assertEqualsWithDelta(7.66, ThrottledClient::duration('7.66s'), 0.001);
        $this->assertEqualsWithDelta(179.56, ThrottledClient::duration('2m59.56s'), 0.001);
        $this->assertEqualsWithDelta(0.35, ThrottledClient::duration('350ms'), 0.001);
        $this->assertSame(0.0, ThrottledClient::duration(null));
    }

    public function test_generator_waits_out_rate_limits_and_applies_review_fixes(): void
    {
        $body = "Perplexity measures how well a model predicts text.\n\n## Explanation\n".str_repeat('Perplexity is the exponentiated average negative log likelihood. ', 40)
            ."\n\n## Example\nA model with perplexity 10 is as unsure as picking among 10 tokens.\n\n## Related terms\n- Cross-entropy";
        $fixedBody = str_replace('picking among 10 tokens', 'choosing uniformly among 10 tokens', $body);
        $ok = fn (string $text) => Http::response(['choices' => [['message' => ['content' => $text]]], 'usage' => ['total_tokens' => 1000]], 200, [
            'x-ratelimit-remaining-tokens' => '100', 'x-ratelimit-reset-tokens' => '7.5s',
            'x-ratelimit-remaining-requests' => '900', 'x-ratelimit-reset-requests' => '1m',
        ]);
        Http::fake(['*' => Http::sequence()
            ->push(['error' => ['message' => 'rate limited']], 429, ['retry-after' => '4'])
            ->pushResponse($ok('DESCRIPTION: '.str_repeat('Perplexity explained simply. ', 8)."\n===\n".$body))
            ->pushResponse($ok("Let me check.\nVERDICT: fixed\nISSUES:\nthinking out loud\nVERDICT: fixed\nISSUES:\n- picking among 10 tokens: uniform choice\n===\n".$fixedBody)),
        ]);
        $waits = [];
        $client = new ThrottledClient('https://ai.test/v1', 'key', 'model', sleeper: function ($s) use (&$waits) {
            $waits[] = $s;
        });

        $result = (new Generator($client, app(Library::class)))->generate(
            ['section' => 'glossary', 'slug' => 'perplexity', 'title' => 'Perplexity', 'track' => 'llm-genai'], [],
        );

        $this->assertSame('passed', $result['page']->review);
        $this->assertStringContainsString('choosing uniformly among 10 tokens', $result['page']->body);
        $this->assertLessThanOrEqual(160, mb_strlen($result['page']->description));
        $this->assertSame(['picking among 10 tokens: uniform choice'], $result['fixed']);
        $this->assertSame(3, $client->calls);
        $this->assertSame(2000, $client->tokensUsed);
        // Waited out the 429 (retry-after + 1), then paced the review call to the token reset.
        $this->assertEqualsWithDelta(5.0, $waits[0], 0.01);
        $this->assertGreaterThan(7.0, $waits[1]);
    }

    public function test_a_daily_quota_stops_the_run_instead_of_flagging_the_page(): void
    {
        Http::fake(['*' => Http::response(['error' => ['message' => 'tokens per day']], 429, ['retry-after' => '3600'])]);
        $client = new ThrottledClient('https://ai.test/v1', 'key', 'model', sleeper: fn () => null);

        $this->expectException(QuotaExhausted::class);
        (new Generator($client, app(Library::class)))->generate(['section' => 'glossary', 'slug' => 'x', 'title' => 'X'], []);
    }

    public function test_a_request_over_the_per_minute_limit_is_retried_smaller(): void
    {
        Http::fake(['*' => Http::sequence()
            ->push(['error' => ['message' => 'Request too large for model `m` in organization `org_abc123` on tokens per minute (TPM): Limit 8000, Requested 8409, please reduce']], 413)
            ->push(['choices' => [['message' => ['content' => 'ok']]], 'usage' => ['total_tokens' => 10]], 200),
        ]);
        $client = new ThrottledClient('https://ai.test/v1', 'key', 'model', sleeper: fn () => null);

        $this->assertSame('ok', $client->chat([['role' => 'user', 'content' => 'hi']], 0.1, 6000));
        Http::assertSent(fn ($r) => $r['max_completion_tokens'] === 5291);
        $this->assertSame('org_… x', ThrottledClient::redact('org_abc123 x'));
    }
}
