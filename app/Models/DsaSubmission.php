<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;

class DsaSubmission extends Model
{
    public const STATUSES = [
        'accepted', 'wrong_answer', 'runtime_error', 'time_limit_exceeded',
        'memory_limit_exceeded', 'compile_error', 'internal_error',
    ];

    protected $guarded = [];

    public function user(): BelongsTo
    {
        return $this->belongsTo(User::class);
    }

    public function problem(): BelongsTo
    {
        return $this->belongsTo(DsaProblem::class, 'dsa_problem_id');
    }

    public function toRow(bool $withCode = false): array
    {
        return [
            'id' => $this->id,
            'language' => $this->language,
            'status' => $this->status,
            'passed' => $this->passed,
            'total' => $this->total,
            'runtime_ms' => $this->runtime_ms,
            'date' => $this->created_at->toDateTimeString(),
        ] + ($withCode ? ['code' => $this->code] : []);
    }
}
