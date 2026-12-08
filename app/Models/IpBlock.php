<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\QueryException;
use Illuminate\Support\Facades\Cache;

class IpBlock extends Model
{
    protected $guarded = [];

    protected function casts(): array
    {
        return ['expires_at' => 'datetime'];
    }

    protected static function booted(): void
    {
        static::saved(fn () => Cache::forget('ip_blocks'));
        static::deleted(fn () => Cache::forget('ip_blocks'));
    }

    /** Blocked IPs, cached so the per-request check costs no query. */
    public static function isBlocked(?string $ip): bool
    {
        if (! $ip) {
            return false;
        }

        try {
            $blocked = Cache::remember('ip_blocks', 600, fn () => static::query()
                ->where(fn ($q) => $q->whereNull('expires_at')->orWhere('expires_at', '>', now()))
                ->get(['ip', 'expires_at'])
                ->mapWithKeys(fn ($b) => [$b->ip => $b->expires_at?->getTimestamp()])
                ->all());
        } catch (QueryException) {
            return false; // table not migrated yet (fresh deploy)
        }

        if (! array_key_exists($ip, $blocked)) {
            return false;
        }

        return $blocked[$ip] === null || $blocked[$ip] > time();
    }
}
