<?php

namespace App\Services\Billing;

use App\Models\Payment;
use App\Models\Plan;
use App\Models\User;
use Illuminate\Http\Client\PendingRequest;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Http;

/**
 * Stripe Checkout in one-time payment mode, called over plain HTTPS (no SDK).
 */
class StripeGateway implements PaymentGateway
{
    private const TOLERANCE_SECONDS = 300;

    public function __construct(private array $config) {}

    public function name(): string
    {
        return 'stripe';
    }

    private function http(): PendingRequest
    {
        return Http::baseUrl($this->config['api'])
            ->withToken((string) $this->config['secret'])
            ->timeout(15)
            ->asForm()
            ->acceptJson();
    }

    public function checkout(Payment $payment, Plan $plan, User $user): array
    {
        $response = $this->http()->post('/checkout/sessions', [
            'mode' => 'payment',
            'customer_email' => $user->email,
            'client_reference_id' => (string) $payment->id,
            'metadata' => ['payment_id' => (string) $payment->id],
            'line_items' => [[
                'quantity' => 1,
                'price_data' => [
                    'currency' => strtolower($payment->currency),
                    'unit_amount' => $payment->amount,
                    'product_data' => ['name' => config('app.name').' – '.$plan->name],
                ],
            ]],
            'success_url' => route('billing.return', $payment).'?session_id={CHECKOUT_SESSION_ID}',
            'cancel_url' => route('billing.index'),
        ]);

        if (! $response->successful() || ! $response->json('url')) {
            throw new GatewayError('Could not start checkout. Please try again.');
        }

        $payment->update(['gateway_order_id' => $response->json('id')]);

        return ['type' => 'redirect', 'url' => $response->json('url')];
    }

    public function confirm(Payment $payment, Request $request): ?string
    {
        $sessionId = (string) $request->query('session_id');
        if ($sessionId === '' || $sessionId !== $payment->gateway_order_id) {
            return null;
        }

        $response = $this->http()->get('/checkout/sessions/'.urlencode($sessionId));

        if (! $response->successful() || $response->json('payment_status') !== 'paid') {
            return null;
        }

        return $response->json('payment_intent') ?? $sessionId;
    }

    public function webhook(Request $request): ?array
    {
        $secret = (string) $this->config['webhook_secret'];
        $header = (string) $request->header('Stripe-Signature');

        $parts = [];
        foreach (explode(',', $header) as $piece) {
            [$k, $v] = array_pad(explode('=', trim($piece), 2), 2, '');
            $parts[$k][] = $v;
        }
        $timestamp = (int) ($parts['t'][0] ?? 0);
        $expected = hash_hmac('sha256', $timestamp.'.'.$request->getContent(), $secret);

        $valid = $secret !== ''
            && abs(time() - $timestamp) <= self::TOLERANCE_SECONDS
            && collect($parts['v1'] ?? [])->contains(fn ($sig) => hash_equals($expected, $sig));

        if (! $valid) {
            throw new InvalidWebhook('Bad Stripe signature');
        }

        $type = $request->json('type');
        $session = $request->json('data.object');

        if (! in_array($type, ['checkout.session.completed', 'checkout.session.async_payment_succeeded'], true)
            || ($session['payment_status'] ?? null) !== 'paid') {
            return null;
        }

        return [$session['id'] ?? null, $session['payment_intent'] ?? $session['id'] ?? null];
    }
}
