<?php

namespace App\Models;

use App\Support\Money;
use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\BelongsTo;

class Payment extends Model
{
    protected $guarded = [];

    protected function casts(): array
    {
        return [
            'amount' => 'integer',
            'paid_at' => 'datetime',
        ];
    }

    public function user(): BelongsTo
    {
        return $this->belongsTo(User::class);
    }

    public function plan(): BelongsTo
    {
        return $this->belongsTo(Plan::class);
    }

    public function isPaid(): bool
    {
        return $this->status === 'paid';
    }

    public function isRefunded(): bool
    {
        return $this->status === 'refunded';
    }

    public function toRow(): array
    {
        return [
            'id' => $this->id,
            'plan' => $this->plan?->name,
            'amount' => Money::format($this->amount, $this->currency),
            'gateway' => $this->gateway,
            'status' => $this->status,
            'reference' => $this->gateway_payment_id ?? $this->gateway_order_id,
            'date' => ($this->paid_at ?? $this->created_at)->toDateTimeString(),
        ];
    }
}
