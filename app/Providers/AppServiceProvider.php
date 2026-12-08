<?php

namespace App\Providers;

use App\Services\Ai\AiClient;
use App\Services\Ai\OpenAiCompatibleClient;
use App\Services\Security\LoginMonitor;
use Illuminate\Auth\Events\Failed;
use Illuminate\Auth\Events\Login;
use Illuminate\Support\Facades\Event;
use Illuminate\Support\Facades\Vite;
use Illuminate\Support\ServiceProvider;

class AppServiceProvider extends ServiceProvider
{
    /**
     * Register any application services.
     */
    public function register(): void
    {
        $this->app->singleton(AiClient::class, fn () => OpenAiCompatibleClient::fromConfig());
    }

    /**
     * Bootstrap any application services.
     */
    public function boot(): void
    {
        Vite::prefetch(concurrency: 3);

        // Sign-in monitoring (IP, country, suspicious-activity flags).
        Event::listen(Login::class, function (Login $event) {
            app(LoginMonitor::class)->record('login', request(), $event->user);
        });
        Event::listen(Failed::class, function (Failed $event) {
            app(LoginMonitor::class)->record('failed', request(), $event->user, $event->credentials['email'] ?? null);
        });
    }
}
