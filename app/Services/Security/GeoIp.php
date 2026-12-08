<?php

namespace App\Services\Security;

use Illuminate\Http\Request;
use Illuminate\Support\Facades\Cache;
use Illuminate\Support\Facades\Http;
use Throwable;

/**
 * Country / network lookup for an IP. Called on login, registration and checkout only,
 * and cached per IP, so it adds no load to normal page views.
 */
class GeoIp
{
    private const EMPTY = ['country_code' => null, 'country' => null, 'asn_name' => null];

    public function lookup(?string $ip, ?Request $request = null): array
    {
        if (! $ip || ! filter_var($ip, FILTER_VALIDATE_IP, FILTER_FLAG_NO_PRIV_RANGE | FILTER_FLAG_NO_RES_RANGE)) {
            return self::EMPTY;
        }

        return match (config('security.geoip.driver')) {
            'header' => $this->fromHeader($request),
            'ipinfo' => $this->fromIpinfo($ip),
            default => self::EMPTY,
        };
    }

    private function fromHeader(?Request $request): array
    {
        $code = strtoupper((string) $request?->header(config('security.geoip.header')));

        // CDNs use XX (unknown) and T1 (Tor); keep T1 so it can be flagged.
        return preg_match('/^[A-Z][A-Z0-9]$/', $code) && $code !== 'XX'
            ? ['country_code' => $code] + self::EMPTY
            : self::EMPTY;
    }

    private function fromIpinfo(string $ip): array
    {
        $token = config('security.geoip.token');
        if (! $token) {
            return self::EMPTY;
        }

        return Cache::remember('geoip:'.$ip, now()->addDays(config('security.geoip.cache_days')), function () use ($ip, $token) {
            try {
                $response = Http::timeout(config('security.geoip.timeout'))
                    ->acceptJson()
                    ->get('https://api.ipinfo.io/lite/'.urlencode($ip), ['token' => $token]);
            } catch (Throwable) {
                return self::EMPTY;
            }

            if (! $response->successful()) {
                return self::EMPTY;
            }

            $code = strtoupper((string) $response->json('country_code'));

            return [
                'country_code' => strlen($code) === 2 ? $code : null,
                'country' => mb_substr((string) $response->json('country'), 0, 64) ?: null,
                'asn_name' => mb_substr((string) $response->json('as_name'), 0, 128) ?: null,
            ];
        });
    }
}
