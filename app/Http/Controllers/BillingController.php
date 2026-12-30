<?php

namespace App\Http\Controllers;

use App\Models\Payment;
use App\Models\Plan;
use App\Services\Billing\BillingService;
use App\Services\Billing\GatewayError;
use App\Services\Billing\GatewayManager;
use App\Services\Security\GeoIp;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class BillingController extends Controller
{
    public function __construct(private BillingService $billing, private GatewayManager $gateways) {}

    public function index(Request $request): Response
    {
        $user = $request->user();

        return Inertia::render('Billing/Index', [
            'status' => $this->billing->status($user),
            'plans' => Plan::where('is_active', true)->orderBy('sort_order')->orderBy('price')->get()->map->toCard(),
            'payments' => $user->payments()->with('plan')->whereIn('status', ['paid', 'refunded'])->latest()->take(20)->get()->map->toRow(),
            'gateway' => config('billing.gateway'),
        ]);
    }

    public function checkout(Request $request, GeoIp $geo): JsonResponse
    {
        $data = $request->validate(['plan_id' => ['required', 'integer']]);
        $plan = Plan::where('is_active', true)->findOrFail($data['plan_id']);

        try {
            $result = $this->billing->startCheckout(
                $request->user(),
                $plan,
                $request->ip(),
                $geo->lookup($request->ip(), $request)['country_code'],
            );
        } catch (GatewayError $e) {
            return response()->json(['message' => $e->getMessage()], 502);
        }

        return response()->json($result);
    }

    /** Browser return from a redirect checkout (Stripe, fake). */
    public function return(Request $request, Payment $payment): RedirectResponse
    {
        return $this->complete($request, $payment);
    }

    /** Browser callback from an embedded checkout (Razorpay). */
    public function confirm(Request $request, Payment $payment): RedirectResponse
    {
        return $this->complete($request, $payment);
    }

    private function complete(Request $request, Payment $payment): RedirectResponse
    {
        abort_unless($payment->user_id === $request->user()->id, 404);

        if ($payment->isPaid() || $payment->isRefunded()) {
            return $this->finished($payment);
        }

        $gatewayPaymentId = $this->gateways->driver($payment->gateway)->confirm($payment, $request);

        if (! $gatewayPaymentId) {
            return redirect()->route('billing.index')
                ->with('status', 'We could not confirm that payment yet. If you were charged, access is added automatically within a few minutes.');
        }

        return $this->finished($this->billing->fulfil($payment, $gatewayPaymentId));
    }

    private function finished(Payment $payment): RedirectResponse
    {
        return redirect()->route('billing.index')->with('status', $payment->isRefunded()
            ? 'This payment was refunded, so it does not add access. Choose a plan to buy again.'
            : 'Payment received. Thank you!');
    }
}
