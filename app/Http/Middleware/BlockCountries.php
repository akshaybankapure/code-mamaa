<?php

namespace App\Http\Middleware;

use App\Services\Security\GeoIp;
use App\Services\Security\LoginMonitor;
use Closure;
use Illuminate\Http\Request;
use Symfony\Component\HttpFoundation\Response;

/** Refuses sign-in and sign-up from countries on SECURITY_BLOCKED_COUNTRIES. */
class BlockCountries
{
    public function __construct(private GeoIp $geo, private LoginMonitor $monitor) {}

    public function handle(Request $request, Closure $next): Response
    {
        if (config('security.blocked_countries')) {
            $country = $this->geo->lookup($request->ip(), $request)['country_code'];

            if ($this->monitor->isBlockedCountry($country)) {
                $this->monitor->record('blocked', $request, null, $request->input('email'));
                abort(403, 'Sign-in is not available in your region.');
            }
        }

        return $next($request);
    }
}
