<?php

namespace App\Http\Middleware;

use Illuminate\Http\Request;
use Inertia\Middleware;

class HandleInertiaRequests extends Middleware
{
    /**
     * The root template that is loaded on the first page visit.
     *
     * @var string
     */
    protected $rootView = 'app';

    /**
     * Determine the current asset version.
     */
    public function version(Request $request): ?string
    {
        return parent::version($request);
    }

    /**
     * Define the props that are shared by default.
     *
     * @return array<string, mixed>
     */
    public function share(Request $request): array
    {
        return [
            ...parent::share($request),
            'auth' => [
                'user' => fn () => $request->user() ? [
                    'id' => $request->user()->id,
                    'name' => $request->user()->name,
                    'email' => $request->user()->email,
                    'email_verified_at' => $request->user()->email_verified_at,
                    'role' => $request->user()->role,
                    'is_staff' => $request->user()->isStaff(),
                    'is_admin' => $request->user()->isAdmin(),
                ] : null,
            ],
            'billing' => fn () => $request->user() && ! $request->user()->isStaff() && config('billing.enforce') ? [
                'on_trial' => $request->user()->onTrial(),
                'trial_days_left' => $request->user()->onTrial()
                    ? (int) ceil(now()->diffInHours($request->user()->trial_ends_at) / 24) : 0,
                'paid' => $request->user()->subscriptions()->active()->exists(),
            ] : null,
            'flash' => [
                'status' => fn () => $request->session()->get('status'),
                'error' => fn () => $request->session()->get('error'),
                'feedback' => fn () => $request->session()->get('feedback'),
            ],
        ];
    }
}
