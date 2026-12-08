<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;

class DsaTestCase extends Model
{
    protected $guarded = [];

    protected function casts(): array
    {
        return ['is_sample' => 'boolean'];
    }

    public function problem(): BelongsTo
    {
        return $this->belongsTo(DsaProblem::class, 'dsa_problem_id');
    }

    /** The shape the browser runner takes. Hidden tests have their values blanked in its results. */
    public function toRunner(): array
    {
        return [
            'id' => $this->id,
            'input' => $this->input,
            'expected' => $this->expected,
            'hidden' => ! $this->is_sample,
        ];
    }
}
