<?php

namespace App\Http\Middleware;

use Closure;
use Illuminate\Http\Request;
use Symfony\Component\HttpFoundation\Response;

/** Admin area: staff (admin or support) only. Pass "admin" to require a full admin. */
class EnsureStaff
{
    public function handle(Request $request, Closure $next, ?string $level = null): Response
    {
        $user = $request->user();

        $allowed = $level === 'admin' ? $user?->isAdmin() : $user?->isStaff();
        abort_unless($allowed, 403);

        return $next($request);
    }
}
