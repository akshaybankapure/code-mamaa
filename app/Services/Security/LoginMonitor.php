<?php

namespace App\Services\Security;

use App\Models\LoginEvent;
use App\Models\User;
use Illuminate\Http\Request;

/**
 * Records sign-in activity with geo data and flags patterns worth a second look.
 */
class LoginMonitor
{
    /** Network names that usually mean a datacenter, VPN or proxy rather than a home or office line. */
    private const HOSTING_PATTERN = '/\b(amazon|aws|google cloud|microsoft|azure|digitalocean|ovh|hetzner|linode|akamai|vultr|contabo|leaseweb|m247|datacamp|choopa|hosting|vpn|proxy)\b/i';

    public const FLAG_LABELS = [
        'new_country' => 'First sign-in from this country',
        'impossible_travel' => 'Country changed within a few hours',
        'many_ips' => 'Many IPs on one account today (possible account sharing)',
        'shared_ip' => 'Many accounts from one IP today',
        'failed_burst' => 'Burst of failed sign-ins from this IP',
        'hosting_network' => 'Datacenter, VPN or proxy network',
        'tor' => 'Tor exit node',
        'blocked_country' => 'Country is on the block list',
    ];

    public function __construct(private GeoIp $geo) {}

    public function record(string $type, Request $request, ?User $user = null, ?string $email = null): LoginEvent
    {
        $ip = (string) $request->ip();
        $geo = $this->geo->lookup($ip, $request);
        $flags = $this->flags($type, $ip, $geo, $user);

        $event = LoginEvent::create([
            'user_id' => $user?->id,
            'type' => $type,
            'email' => $email ? mb_substr(strtolower($email), 0, 255) : $user?->email,
            'ip' => $ip,
            'user_agent' => mb_substr((string) $request->userAgent(), 0, 255) ?: null,
            'country_code' => $geo['country_code'],
            'country' => $geo['country'],
            'asn_name' => $geo['asn_name'],
            'flags' => $flags ?: null,
            'suspicious' => $flags !== [],
            'created_at' => now(),
        ]);

        if ($user && in_array($type, ['login', 'register'], true)) {
            $user->forceFill([
                'last_login_at' => now(),
                'last_login_ip' => $ip,
                'country_code' => $geo['country_code'] ?? $user->country_code,
                'last_seen_at' => now(),
            ])->saveQuietly();
        }

        return $event;
    }

    public function isBlockedCountry(?string $code): bool
    {
        return $code !== null && in_array($code, config('security.blocked_countries', []), true);
    }

    private function flags(string $type, string $ip, array $geo, ?User $user): array
    {
        $limits = config('security.flags');
        $country = $geo['country_code'];
        $flags = [];

        $failed = LoginEvent::where('ip', $ip)->where('type', 'failed')
            ->where('created_at', '>=', now()->subHour())->count() + ($type === 'failed' ? 1 : 0);
        if ($failed >= $limits['failed_attempts_per_ip_hour']) {
            $flags[] = 'failed_burst';
        }

        if ($country === 'T1') {
            $flags[] = 'tor';
        }
        if ($geo['asn_name'] && preg_match(self::HOSTING_PATTERN, $geo['asn_name'])) {
            $flags[] = 'hosting_network';
        }
        if ($this->isBlockedCountry($country)) {
            $flags[] = 'blocked_country';
        }

        if ($type === 'login' && $user) {
            $previous = LoginEvent::where('user_id', $user->id)->whereIn('type', ['login', 'register']);

            if ($country && (clone $previous)->whereNotNull('country_code')->exists()
                && ! (clone $previous)->where('country_code', $country)->exists()) {
                $flags[] = 'new_country';
            }

            $last = (clone $previous)->whereNotNull('country_code')->latest('created_at')->latest('id')->first();
            if ($country && $last && $last->country_code !== $country
                && $last->created_at->gte(now()->subHours($limits['impossible_travel_hours']))) {
                $flags[] = 'impossible_travel';
            }

            $ips = (clone $previous)->where('created_at', '>=', now()->subDay())
                ->where('ip', '!=', $ip)->distinct()->count('ip') + 1;
            if ($ips >= $limits['ips_per_account_day']) {
                $flags[] = 'many_ips';
            }
        }

        if (in_array($type, ['login', 'register'], true)) {
            $accounts = LoginEvent::where('ip', $ip)->whereIn('type', ['login', 'register'])
                ->where('created_at', '>=', now()->subDay())
                ->when($user, fn ($q) => $q->where('user_id', '!=', $user->id))
                ->distinct()->count('user_id') + 1;
            if ($accounts >= $limits['accounts_per_ip_day']) {
                $flags[] = 'shared_ip';
            }
        }

        return array_values(array_unique($flags));
    }
}
