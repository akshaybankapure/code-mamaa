<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;
use Illuminate\Database\Eloquent\Relations\HasMany;

class Lesson extends Model
{
    protected $guarded = [];

    protected function casts(): array
    {
        return [
            'key_points' => 'array',
            'blocks' => 'array',
            'draft' => 'array',
            'draft_updated_at' => 'datetime',
            'published_at' => 'datetime',
        ];
    }

    public function skill(): BelongsTo
    {
        return $this->belongsTo(Skill::class);
    }

    public function revisions(): HasMany
    {
        return $this->hasMany(LessonRevision::class)->latest('id');
    }

    public function isPublished(): bool
    {
        return $this->published_at !== null && ! empty($this->blocks);
    }

    /** draft | published | changes (published, with unpublished edits) | empty */
    public function status(): string
    {
        return match (true) {
            $this->isPublished() && $this->draft !== null => 'changes',
            $this->isPublished() => 'published',
            $this->draft !== null => 'draft',
            default => 'empty',
        };
    }
}
