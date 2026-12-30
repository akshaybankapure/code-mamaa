<?php

namespace App\Services\Billing;

use App\Models\Payment;
use App\Models\Plan;
use App\Models\Subscription;
use App\Models\User;
use Illuminate\Support\Carbon;
use Illuminate\Support\Facades\DB;

class BillingService
{
    public function __construct(private GatewayManager $gateways) {}

    /** Create a pending payment and hand back what the browser needs to pay it. */
    public function startCheckout(User $user, Plan $plan, ?string $ip, ?string $country): array
    {
        $gateway = $this->gateways->default();

        $payment = $user->payments()->create([
            'plan_id' => $plan->id,
            'gateway' => $gateway->name(),
            'amount' => $plan->price,
            'currency' => $plan->currency,
            'status' => 'created',
            'ip' => $ip,
            'country_code' => $country,
        ]);

        try {
            return $gateway->checkout($payment, $plan, $user) + ['payment_id' => $payment->id];
        } catch (GatewayError $e) {
            $payment->update(['status' => 'failed']);
            throw $e;
        }
    }

    /**
     * Mark a payment as paid and grant access. Safe to call twice (return page and webhook race).
     * A refunded payment is final: a late or repeated confirmation leaves it unchanged.
     */
    public function fulfil(Payment $payment, string $gatewayPaymentId): Payment
    {
        return DB::transaction(function () use ($payment, $gatewayPaymentId) {
            $payment = Payment::whereKey($payment->id)->lockForUpdate()->firstOrFail();

            if ($payment->isPaid() || $payment->isRefunded()) {
                return $payment;
            }

            $plan = $payment->plan;
            $subscription = $this->extend($payment->user, $plan?->duration_days ?? 30, $plan, 'payment');

            $payment->update([
                'status' => 'paid',
                'gateway_payment_id' => $gatewayPaymentId,
                'subscription_id' => $subscription->id,
                'paid_at' => now(),
            ]);

            return $payment;
        });
    }

    /** Add access days, stacking on top of any access the user already has, including purchases that have not started yet. */
    public function extend(User $user, int $days, ?Plan $plan, string $source): Subscription
    {
        $currentEnd = $user->subscriptions()->whereNull('cancelled_at')->where('ends_at', '>', now())->max('ends_at');
        $start = $currentEnd ? max(now(), Carbon::parse($currentEnd)) : now();

        return $user->subscriptions()->create([
            'plan_id' => $plan?->id,
            'source' => $source,
            'starts_at' => $start,
            'ends_at' => $start->copy()->addDays($days),
        ]);
    }

    /** Summary of the learner's access for the UI. */
    public function status(User $user): array
    {
        $subs = $user->subscriptions()->whereNull('cancelled_at')->where('ends_at', '>', now())->get();
        $accessUntil = $subs->max('ends_at');
        $current = $subs->first(fn ($s) => $s->starts_at <= now());

        return [
            'enforced' => (bool) config('billing.enforce'),
            'has_access' => $user->hasAccess(),
            'on_trial' => $user->onTrial() && ! $current,
            'trial_ends_at' => $user->trial_ends_at?->toDateString(),
            'trial_days_left' => $user->onTrial() ? (int) ceil(now()->diffInHours($user->trial_ends_at) / 24) : 0,
            'plan' => $current?->plan?->name ?? ($current ? 'Complimentary access' : null),
            'access_until' => $accessUntil?->toDateString(),
        ];
    }
}
