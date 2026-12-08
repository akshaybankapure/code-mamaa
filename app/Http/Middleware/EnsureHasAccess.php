<?php

namespace App\Http\Middleware;

use Closure;
use Illuminate\Http\Request;
use Symfony\Component\HttpFoundation\Response;

/** Learners need an active trial or paid plan for the learning features. */
class EnsureHasAccess
{
    public function handle(Request $request, Closure $next): Response
    {
        if ($request->user() && ! $request->user()->hasAccess()) {
            return redirect()->route('billing.index')
                ->with('status', 'Your free trial has ended. Choose a plan to keep going.');
        }

        return $next($request);
    }
}
