<?php

namespace App\Services\Billing;

use App\Models\Payment;
use App\Models\Plan;
use App\Models\User;
use Illuminate\Http\Request;

interface PaymentGateway
{
    public function name(): string;

    /**
     * Create the order or checkout session at the gateway and store its id on the payment.
     *
     * @return array{type: string, url?: string, options?: array}
     */
    public function checkout(Payment $payment, Plan $plan, User $user): array;

    /**
     * Verify the browser's return from checkout. Returns the gateway payment id when paid.
     */
    public function confirm(Payment $payment, Request $request): ?string;

    /**
     * Verify a webhook and return [order id, payment id] for a successful payment, or null to ignore.
     *
     * @throws InvalidWebhook
     */
    public function webhook(Request $request): ?array;
}
