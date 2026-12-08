<?php

namespace App\Http\Middleware;

use App\Models\IpBlock;
use Closure;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Auth;
use Symfony\Component\HttpFoundation\Response;

/**
 * Runs on every web request: blocks listed IPs, signs out suspended accounts and
 * records "last seen" at most every few minutes (one small UPDATE, not one per request).
 */
class SecurityGate
{
    private const SEEN_EVERY_SECONDS = 300;

    public function handle(Request $request, Closure $next): Response
    {
        abort_if(IpBlock::isBlocked($request->ip()), 403, 'Access from your network has been blocked.');

        $user = $request->user();

        if ($user?->isSuspended()) {
            Auth::guard('web')->logout();
            $request->session()->invalidate();
            $request->session()->regenerateToken();

            return redirect()->route('login')->with('status', 'Your account has been suspended. Contact support if you think this is a mistake.');
        }

        if ($user && (! $user->last_seen_at || $user->last_seen_at->diffInSeconds(now()) > self::SEEN_EVERY_SECONDS)) {
            $user->forceFill(['last_seen_at' => now()])->saveQuietly();
        }

        return $next($request);
    }
}
