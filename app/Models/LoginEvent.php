<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;

class LoginEvent extends Model
{
    public const UPDATED_AT = null;

    protected $guarded = [];

    protected function casts(): array
    {
        return [
            'flags' => 'array',
            'suspicious' => 'boolean',
            'reviewed_at' => 'datetime',
            'created_at' => 'datetime',
        ];
    }

    public function user(): BelongsTo
    {
        return $this->belongsTo(User::class);
    }

    public function toRow(): array
    {
        return [
            'id' => $this->id,
            'type' => $this->type,
            'user' => $this->user ? ['id' => $this->user->id, 'name' => $this->user->name, 'email' => $this->user->email] : null,
            'email' => $this->email,
            'ip' => $this->ip,
            'country_code' => $this->country_code,
            'country' => $this->country,
            'network' => $this->asn_name,
            'user_agent' => $this->user_agent,
            'flags' => $this->flags ?? [],
            'suspicious' => $this->suspicious,
            'reviewed' => $this->reviewed_at !== null,
            'date' => $this->created_at->toDateTimeString(),
        ];
    }
}
