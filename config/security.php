<?php

return [
    // IP geolocation for login events only (never per request).
    // Drivers: none | header | ipinfo
    //  - header: trust a country header set by a CDN in front of the app (e.g. CF-IPCountry).
    //  - ipinfo: IPinfo Lite API (free, country + ASN). Needs GEOIP_TOKEN. Results cached per IP.
    'geoip' => [
        'driver' => env('GEOIP_DRIVER', 'none'),
        'header' => env('GEOIP_HEADER', 'CF-IPCountry'),
        'token' => env('GEOIP_TOKEN'),
        'timeout' => 2,
        'cache_days' => 14,
    ],

    // Thresholds for suspicious-activity flags on login.
    'flags' => [
        'failed_attempts_per_ip_hour' => 5,
        'accounts_per_ip_day' => 4,
        'ips_per_account_day' => 4,
        'impossible_travel_hours' => 3,
    ],

    // ISO country codes that may not sign in or register, e.g. "XX,YY".
    'blocked_countries' => array_filter(explode(',', strtoupper((string) env('SECURITY_BLOCKED_COUNTRIES', '')))),

    // Keep login events for this many days (pruned by `php artisan security:prune`).
    'retention_days' => (int) env('SECURITY_RETENTION_DAYS', 180),
];
