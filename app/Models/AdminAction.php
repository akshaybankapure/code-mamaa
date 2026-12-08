<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;

class AdminAction extends Model
{
    public const UPDATED_AT = null;

    protected $guarded = [];

    protected function casts(): array
    {
        return ['meta' => 'array', 'created_at' => 'datetime'];
    }

    public function actor(): BelongsTo
    {
        return $this->belongsTo(User::class, 'actor_id');
    }

    public static function record(string $action, ?Model $target = null, array $meta = []): self
    {
        return static::create([
            'actor_id' => auth()->id(),
            'action' => $action,
            'target_type' => $target ? class_basename($target) : null,
            'target_id' => $target?->getKey(),
            'meta' => $meta ?: null,
            'ip' => request()?->ip(),
            'created_at' => now(),
        ]);
    }

    public function toRow(): array
    {
        return [
            'id' => $this->id,
            'actor' => $this->actor?->name ?? 'System',
            'action' => $this->action,
            'target' => $this->target_type ? "{$this->target_type} #{$this->target_id}" : null,
            'target_type' => $this->target_type,
            'target_id' => $this->target_id,
            'meta' => $this->meta ?? [],
            'ip' => $this->ip,
            'date' => $this->created_at->toDateTimeString(),
        ];
    }
}
