<?php

namespace App\Providers;

use App\Services\Ai\AiClient;
use App\Services\Ai\OpenAiCompatibleClient;
use Illuminate\Support\Facades\Vite;
use Illuminate\Support\ServiceProvider;

class AppServiceProvider extends ServiceProvider
{
    /**
     * Register any application services.
     */
    public function register(): void
    {
        $this->app->singleton(AiClient::class, fn () => new OpenAiCompatibleClient(
            config('ai.base_url'),
            config('ai.api_key'),
            config('ai.model'),
            config('ai.timeout'),
        ));
    }

    /**
     * Bootstrap any application services.
     */
    public function boot(): void
    {
        Vite::prefetch(concurrency: 3);
    }
}
