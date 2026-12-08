<?php

namespace App\Services\Billing;

use InvalidArgumentException;

class GatewayManager
{
    public function default(): PaymentGateway
    {
        return $this->driver((string) config('billing.gateway'));
    }

    public function driver(string $name): PaymentGateway
    {
        return match ($name) {
            'razorpay' => new RazorpayGateway(config('billing.razorpay')),
            'stripe' => new StripeGateway(config('billing.stripe')),
            'fake' => app()->isProduction()
                ? throw new InvalidArgumentException('The fake payment gateway cannot be used in production.')
                : new FakeGateway,
            default => throw new InvalidArgumentException("Unknown payment gateway [{$name}]."),
        };
    }
}
