<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;
use Illuminate\Database\Eloquent\Relations\HasMany;

class Question extends Model
{
    public const MCQ = 'mcq';

    public const EXPLAIN = 'explain';

    protected $guarded = [];

    protected function casts(): array
    {
        return ['options' => 'array', 'rubric' => 'array'];
    }

    public function assessmentAnswers(): HasMany
    {
        return $this->hasMany(AssessmentAnswer::class);
    }

    public function practiceAttempts(): HasMany
    {
        return $this->hasMany(PracticeAttempt::class);
    }

    public function skill(): BelongsTo
    {
        return $this->belongsTo(Skill::class);
    }

    /** Fields safe to send to the browser before the learner answers. */
    public function toPublic(): array
    {
        return [
            'id' => $this->id,
            'type' => $this->type,
            'difficulty' => $this->difficulty,
            'prompt' => $this->prompt,
            'options' => $this->options,
        ];
    }
}
