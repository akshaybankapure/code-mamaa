<?php

namespace App\Services\Billing;

use App\Models\Payment;
use App\Models\Plan;
use App\Models\User;
use Illuminate\Http\Request;

/**
 * Local and test gateway: checkout succeeds immediately. Refused in production.
 */
class FakeGateway implements PaymentGateway
{
    public function name(): string
    {
        return 'fake';
    }

    public function checkout(Payment $payment, Plan $plan, User $user): array
    {
        $payment->update(['gateway_order_id' => 'fake_order_'.$payment->id]);

        return ['type' => 'redirect', 'url' => route('billing.return', $payment).'?fake=1'];
    }

    public function confirm(Payment $payment, Request $request): ?string
    {
        return $request->boolean('fake') ? 'fake_pay_'.$payment->id : null;
    }

    public function webhook(Request $request): ?array
    {
        throw new InvalidWebhook('The fake gateway has no webhooks');
    }
}
