<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;
use Illuminate\Database\Eloquent\Relations\HasMany;

class MockInterview extends Model
{
    protected $guarded = [];

    protected function casts(): array
    {
        return [
            'scorecard' => 'array',
            'question_ids' => 'array',
            'completed_at' => 'datetime',
        ];
    }

    public function user(): BelongsTo
    {
        return $this->belongsTo(User::class);
    }

    public function messages(): HasMany
    {
        return $this->hasMany(MockMessage::class)->orderBy('id');
    }

    public function roundLabel(): string
    {
        return config("learning.rounds.{$this->round_type}.label", $this->round_type);
    }
}
