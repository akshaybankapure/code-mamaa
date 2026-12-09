<?php

namespace App\Http\Middleware;

use Closure;
use Illuminate\Http\Request;
use Symfony\Component\HttpFoundation\Cookie;
use Symfony\Component\HttpFoundation\Response;

/**
 * Sets a readable "cm_in=1" cookie while someone is signed in, and clears it when they are not.
 * The static library pages check it, so only signed-in readers ever call the app from those
 * pages; anonymous visitors (and search engines) get plain static HTML and never touch PHP.
 * It holds no identity: the session cookie still decides who the reader is.
 */
class SignedInHint
{
    public const COOKIE = 'cm_in';

    public function handle(Request $request, Closure $next): Response
    {
        $response = $next($request);
        $signedIn = $request->user() !== null;
        $has = $request->cookies->get(self::COOKIE) === '1';

        if ($signedIn && ! $has) {
            $response->headers->setCookie(new Cookie(self::COOKIE, '1', now()->addDays(30), '/', null, $request->isSecure(), false, false, 'lax'));
        } elseif (! $signedIn && $has) {
            $response->headers->clearCookie(self::COOKIE, '/', null, $request->isSecure(), false, 'lax');
        }

        return $response;
    }
}
