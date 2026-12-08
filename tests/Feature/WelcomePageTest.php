<?php

namespace Tests\Feature;

use Database\Seeders\ContentSeeder;
use Database\Seeders\DsaSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class WelcomePageTest extends TestCase
{
    use RefreshDatabase;

    public function test_landing_page_shows_real_curriculum_numbers_and_a_sample_question(): void
    {
        $this->seed([ContentSeeder::class, DsaSeeder::class]);

        $this->get('/')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->component('Welcome')
            ->where('stats.tracks', 8)
            ->where('stats.skills', 24)
            ->where('stats.problems', 45)
            ->where('stats.ml_problems', 14)
            ->has('tracks', 8)
            ->has('tracks.0.skills', 3)
            ->has('sample.options', 4)
            ->has('sample.answer'));
    }

    public function test_landing_page_works_on_an_empty_database(): void
    {
        $this->get('/')->assertOk()->assertInertia(fn (Assert $p) => $p
            ->where('stats.questions', 0)
            ->where('sample', null));
    }
}
