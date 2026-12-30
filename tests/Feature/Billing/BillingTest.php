<?php

namespace Tests\Feature\Billing;

use App\Models\Payment;
use App\Models\Plan;
use App\Models\User;
use App\Services\Billing\BillingService;
use App\Services\Billing\GatewayManager;
use Database\Seeders\PlanSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Support\Facades\Http;
use Tests\TestCase;

class BillingTest extends TestCase
{
    use RefreshDatabase;

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed(PlanSeeder::class);
    }

    private function plan(): Plan
    {
        return Plan::where('slug', 'monthly')->firstOrFail();
    }

    public function test_new_registration_starts_a_free_trial(): void
    {
        $this->post('/register', [
            'name' => 'New Learner',
            'email' => 'new@example.com',
            'password' => 'password',
            'password_confirmation' => 'password',
        ]);

        $user = User::where('email', 'new@example.com')->first();
        $this->assertTrue($user->onTrial());
        $this->assertTrue($user->hasAccess());
        $this->assertSame(1, $user->loginEvents()->where('type', 'login')->count());
    }

    public function test_expired_trial_is_sent_to_billing(): void
    {
        $user = User::factory()->onboarded()->trialExpired()->create();

        $this->actingAs($user)->get('/dashboard')->assertRedirect(route('billing.index'));
        $this->actingAs($user)->get('/billing')->assertOk();
    }

    public function test_billing_can_be_switched_off(): void
    {
        config(['billing.enforce' => false]);
        $user = User::factory()->onboarded()->trialExpired()->create();

        $this->actingAs($user)->get('/dashboard')->assertOk();
    }

    public function test_fake_checkout_grants_access_once(): void
    {
        $user = User::factory()->onboarded()->trialExpired()->create();

        $res = $this->actingAs($user)->postJson('/billing/checkout', ['plan_id' => $this->plan()->id])
            ->assertOk()->assertJson(['type' => 'redirect']);
        $payment = Payment::findOrFail($res->json('payment_id'));

        $this->actingAs($user)->get(route('billing.return', $payment).'?fake=1')->assertRedirect(route('billing.index'));
        $this->actingAs($user)->get(route('billing.return', $payment).'?fake=1');

        $this->assertSame('paid', $payment->fresh()->status);
        $this->assertSame(1, $user->subscriptions()->count());
        $this->assertTrue($user->fresh()->hasAccess());
        $this->actingAs($user)->get('/dashboard')->assertOk();
    }

    public function test_reopening_the_return_link_does_not_restore_a_refunded_payment(): void
    {
        $user = User::factory()->onboarded()->trialExpired()->create();
        $payment = $user->payments()->create([
            'plan_id' => $this->plan()->id, 'gateway' => 'fake', 'gateway_payment_id' => 'fake_1',
            'amount' => 99900, 'currency' => 'INR', 'status' => 'refunded',
        ]);

        $this->actingAs($user)->get(route('billing.return', $payment).'?fake=1')
            ->assertRedirect(route('billing.index'))
            ->assertSessionHas('status', 'This payment was refunded, so it does not add access. Choose a plan to buy again.');

        $this->assertSame('refunded', $payment->fresh()->status);
        $this->assertSame(0, $user->subscriptions()->count());
        $this->assertFalse($user->fresh()->hasAccess());
    }

    public function test_repeated_webhook_does_not_restore_a_refunded_payment(): void
    {
        config(['billing.razorpay.webhook_secret' => 'whsec']);
        $user = User::factory()->trialExpired()->create();
        $payment = $user->payments()->create([
            'plan_id' => $this->plan()->id, 'gateway' => 'razorpay', 'gateway_order_id' => 'order_R',
            'gateway_payment_id' => 'pay_R', 'amount' => 99900, 'currency' => 'INR', 'status' => 'refunded',
        ]);
        $body = json_encode([
            'event' => 'payment.captured',
            'payload' => ['payment' => ['entity' => ['id' => 'pay_R', 'order_id' => 'order_R']]],
        ]);

        $this->call('POST', '/webhooks/razorpay', [], [], [], [
            'HTTP_X_RAZORPAY_SIGNATURE' => hash_hmac('sha256', $body, 'whsec'),
            'CONTENT_TYPE' => 'application/json',
        ], $body)->assertOk();

        $this->assertSame('refunded', $payment->fresh()->status);
        $this->assertSame(0, $user->subscriptions()->count());
    }

    public function test_second_purchase_stacks_after_current_access(): void
    {
        $user = User::factory()->create();
        $billing = app(BillingService::class);

        $first = $billing->extend($user, 30, $this->plan(), 'payment');
        $second = $billing->extend($user, 30, $this->plan(), 'payment');

        $this->assertTrue($second->starts_at->equalTo($first->ends_at));
    }

    public function test_third_purchase_stacks_after_access_that_has_not_started_yet(): void
    {
        $this->freezeSecond();
        $user = User::factory()->create();
        $billing = app(BillingService::class);

        $billing->extend($user, 30, $this->plan(), 'payment');
        $second = $billing->extend($user, 30, $this->plan(), 'payment');
        $third = $billing->extend($user, 30, $this->plan(), 'grant');

        $this->assertTrue($third->starts_at->equalTo($second->ends_at));
        $this->assertSame(now()->addDays(90)->toDateString(), $billing->status($user)['access_until']);
    }

    public function test_cancelled_and_expired_access_is_ignored_when_stacking(): void
    {
        $this->freezeSecond();
        $user = User::factory()->create();
        $billing = app(BillingService::class);

        $billing->extend($user, 30, $this->plan(), 'payment')->update(['cancelled_at' => now()]);
        $user->subscriptions()->create(['source' => 'payment', 'starts_at' => now()->subDays(40), 'ends_at' => now()->subDays(10)]);

        $this->assertTrue($billing->extend($user, 30, $this->plan(), 'payment')->starts_at->equalTo(now()));
    }

    public function test_cannot_confirm_someone_elses_payment(): void
    {
        $owner = User::factory()->create();
        $payment = $owner->payments()->create(['plan_id' => $this->plan()->id, 'gateway' => 'fake', 'amount' => 100, 'currency' => 'INR']);

        $this->actingAs(User::factory()->create())->get(route('billing.return', $payment).'?fake=1')->assertNotFound();
        $this->assertSame('created', $payment->fresh()->status);
    }

    public function test_inactive_plan_cannot_be_bought(): void
    {
        $plan = $this->plan();
        $plan->update(['is_active' => false]);

        $this->actingAs(User::factory()->create())->postJson('/billing/checkout', ['plan_id' => $plan->id])->assertNotFound();
    }

    public function test_razorpay_order_and_signature_flow(): void
    {
        config([
            'billing.gateway' => 'razorpay',
            'billing.razorpay.key_id' => 'rzp_test_key',
            'billing.razorpay.key_secret' => 'secret',
        ]);
        Http::fake(['api.razorpay.com/v1/orders' => Http::response(['id' => 'order_ABC'], 200)]);
        $user = User::factory()->onboarded()->trialExpired()->create();

        $res = $this->actingAs($user)->postJson('/billing/checkout', ['plan_id' => $this->plan()->id])
            ->assertOk()
            ->assertJsonPath('type', 'razorpay')
            ->assertJsonPath('options.order_id', 'order_ABC')
            ->assertJsonPath('options.amount', 99900);
        $payment = Payment::findOrFail($res->json('payment_id'));

        Http::assertSent(fn ($r) => $r['amount'] === 99900 && $r['currency'] === 'INR');

        // A forged signature is refused.
        $this->actingAs($user)->post(route('billing.confirm', $payment), [
            'razorpay_order_id' => 'order_ABC',
            'razorpay_payment_id' => 'pay_1',
            'razorpay_signature' => 'forged',
        ]);
        $this->assertSame('created', $payment->fresh()->status);

        $this->actingAs($user)->post(route('billing.confirm', $payment), [
            'razorpay_order_id' => 'order_ABC',
            'razorpay_payment_id' => 'pay_1',
            'razorpay_signature' => hash_hmac('sha256', 'order_ABC|pay_1', 'secret'),
        ])->assertRedirect(route('billing.index'));

        $this->assertSame('paid', $payment->fresh()->status);
        $this->assertSame('pay_1', $payment->fresh()->gateway_payment_id);
    }

    public function test_razorpay_webhook_requires_valid_signature(): void
    {
        config(['billing.razorpay.webhook_secret' => 'whsec']);
        $user = User::factory()->create();
        $payment = $user->payments()->create([
            'plan_id' => $this->plan()->id, 'gateway' => 'razorpay', 'gateway_order_id' => 'order_W',
            'amount' => 99900, 'currency' => 'INR',
        ]);
        $body = json_encode([
            'event' => 'payment.captured',
            'payload' => ['payment' => ['entity' => ['id' => 'pay_W', 'order_id' => 'order_W']]],
        ]);

        $this->call('POST', '/webhooks/razorpay', [], [], [], ['HTTP_X_RAZORPAY_SIGNATURE' => 'bad', 'CONTENT_TYPE' => 'application/json'], $body)
            ->assertStatus(400);
        $this->assertSame('created', $payment->fresh()->status);

        $this->call('POST', '/webhooks/razorpay', [], [], [], [
            'HTTP_X_RAZORPAY_SIGNATURE' => hash_hmac('sha256', $body, 'whsec'),
            'CONTENT_TYPE' => 'application/json',
        ], $body)->assertOk();

        $this->assertSame('paid', $payment->fresh()->status);
        $this->assertTrue($user->fresh()->hasAccess());
    }

    public function test_stripe_checkout_and_webhook(): void
    {
        config(['billing.gateway' => 'stripe', 'billing.stripe.secret' => 'sk_test', 'billing.stripe.webhook_secret' => 'whsec_s']);
        Http::fake(['api.stripe.com/v1/checkout/sessions' => Http::response(['id' => 'cs_1', 'url' => 'https://checkout.stripe.test/cs_1'])]);
        $user = User::factory()->trialExpired()->create();

        $res = $this->actingAs($user)->postJson('/billing/checkout', ['plan_id' => $this->plan()->id])
            ->assertOk()->assertJson(['type' => 'redirect', 'url' => 'https://checkout.stripe.test/cs_1']);
        $payment = Payment::findOrFail($res->json('payment_id'));

        $body = json_encode(['type' => 'checkout.session.completed', 'data' => ['object' => [
            'id' => 'cs_1', 'payment_status' => 'paid', 'payment_intent' => 'pi_1',
        ]]]);
        $t = time();
        $sig = 't='.$t.',v1='.hash_hmac('sha256', $t.'.'.$body, 'whsec_s');

        $this->call('POST', '/webhooks/stripe', [], [], [], ['HTTP_STRIPE_SIGNATURE' => $sig, 'CONTENT_TYPE' => 'application/json'], $body)
            ->assertOk();

        $this->assertSame('paid', $payment->fresh()->status);
        $this->assertSame('pi_1', $payment->fresh()->gateway_payment_id);
    }

    public function test_fake_gateway_is_refused_in_production(): void
    {
        $this->app['env'] = 'production';

        $this->expectException(\InvalidArgumentException::class);
        app(GatewayManager::class)->driver('fake');
    }
}
