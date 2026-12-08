<?php

namespace App\Services\Billing;

use App\Models\Payment;
use App\Models\Plan;
use App\Models\User;
use Illuminate\Http\Client\PendingRequest;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Http;

/**
 * Razorpay Standard Checkout: server creates an order, the browser opens Checkout.js,
 * and the returned signature is verified with HMAC-SHA256(order_id|payment_id, key_secret).
 */
class RazorpayGateway implements PaymentGateway
{
    public function __construct(private array $config) {}

    public function name(): string
    {
        return 'razorpay';
    }

    private function http(): PendingRequest
    {
        return Http::baseUrl($this->config['api'])
            ->withBasicAuth((string) $this->config['key_id'], (string) $this->config['key_secret'])
            ->timeout(15)
            ->acceptJson();
    }

    public function checkout(Payment $payment, Plan $plan, User $user): array
    {
        $response = $this->http()->post('/orders', [
            'amount' => $payment->amount,
            'currency' => $payment->currency,
            'receipt' => 'pay_'.$payment->id,
            'notes' => ['payment_id' => (string) $payment->id, 'plan' => $plan->slug],
        ]);

        if (! $response->successful() || ! $response->json('id')) {
            throw new GatewayError('Could not create the order. Please try again.');
        }

        $payment->update(['gateway_order_id' => $response->json('id')]);

        return [
            'type' => 'razorpay',
            'options' => [
                'key' => $this->config['key_id'],
                'order_id' => $payment->gateway_order_id,
                'amount' => $payment->amount,
                'currency' => $payment->currency,
                'name' => config('app.name'),
                'description' => $plan->name,
                'prefill' => ['name' => $user->name, 'email' => $user->email],
                'notes' => ['payment_id' => (string) $payment->id],
            ],
        ];
    }

    public function confirm(Payment $payment, Request $request): ?string
    {
        $orderId = (string) $request->input('razorpay_order_id');
        $paymentId = (string) $request->input('razorpay_payment_id');
        $signature = (string) $request->input('razorpay_signature');

        if ($orderId === '' || $orderId !== $payment->gateway_order_id || $paymentId === '') {
            return null;
        }

        $expected = hash_hmac('sha256', $orderId.'|'.$paymentId, (string) $this->config['key_secret']);

        return hash_equals($expected, $signature) ? $paymentId : null;
    }

    public function webhook(Request $request): ?array
    {
        $secret = (string) $this->config['webhook_secret'];
        $signature = (string) $request->header('X-Razorpay-Signature');

        if ($secret === '' || ! hash_equals(hash_hmac('sha256', $request->getContent(), $secret), $signature)) {
            throw new InvalidWebhook('Bad Razorpay signature');
        }

        $event = $request->json('event');
        if (! in_array($event, ['payment.captured', 'order.paid'], true)) {
            return null;
        }

        $entity = $request->json('payload.payment.entity');

        return $entity ? [$entity['order_id'] ?? null, $entity['id'] ?? null] : null;
    }
}
