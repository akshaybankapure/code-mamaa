<?php

namespace App\Http\Controllers;

use App\Models\Payment;
use App\Services\Billing\BillingService;
use App\Services\Billing\GatewayManager;
use App\Services\Billing\InvalidWebhook;
use Illuminate\Http\Request;
use Illuminate\Http\Response;
use Illuminate\Support\Facades\Log;

/**
 * Server-to-server payment confirmation, so access is granted even if the
 * learner closes the tab before returning to the site.
 */
class WebhookController extends Controller
{
    public function __invoke(Request $request, string $gateway, GatewayManager $gateways, BillingService $billing): Response
    {
        try {
            $result = $gateways->driver($gateway)->webhook($request);
        } catch (InvalidWebhook $e) {
            Log::warning("Rejected {$gateway} webhook", ['ip' => $request->ip(), 'reason' => $e->getMessage()]);

            return response('Invalid signature', 400);
        }

        if ($result) {
            [$orderId, $paymentId] = $result;
            $payment = $orderId ? Payment::where('gateway', $gateway)->where('gateway_order_id', $orderId)->first() : null;

            if ($payment && $paymentId) {
                $billing->fulfil($payment, $paymentId);
            }
        }

        return response('ok');
    }
}
