<?php

namespace Tests\Feature\Security;

use App\Models\IpBlock;
use App\Models\LoginEvent;
use App\Models\User;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Support\Facades\Http;
use Tests\TestCase;

class LoginMonitorTest extends TestCase
{
    use RefreshDatabase;

    private function login(User $user, string $ip, array $headers = [], string $password = 'password')
    {
        return $this->withServerVariables(['REMOTE_ADDR' => $ip])->withHeaders($headers)
            ->post('/login', ['email' => $user->email, 'password' => $password]);
    }

    public function test_successful_and_failed_logins_are_recorded(): void
    {
        $user = User::factory()->create();

        $this->login($user, '8.8.8.8', [], 'wrong');
        $this->assertGuest();
        $this->login($user, '8.8.8.8');
        $this->assertAuthenticated();

        $this->assertSame(['failed', 'login'], LoginEvent::orderBy('id')->pluck('type')->all());
        $this->assertSame('8.8.8.8', $user->fresh()->last_login_ip);
    }

    public function test_country_change_is_flagged_with_header_geo(): void
    {
        config(['security.geoip.driver' => 'header']);
        $user = User::factory()->create();

        $this->login($user, '8.8.8.8', ['CF-IPCountry' => 'IN']);
        $this->post('/logout');
        $this->login($user, '1.1.1.1', ['CF-IPCountry' => 'US']);

        $last = LoginEvent::latest('id')->first();
        $this->assertSame('US', $last->country_code);
        $this->assertTrue($last->suspicious);
        $this->assertContains('new_country', $last->flags);
        $this->assertContains('impossible_travel', $last->flags);
        $this->assertSame('US', $user->fresh()->country_code);
    }

    public function test_ipinfo_lookup_is_cached_and_flags_hosting_networks(): void
    {
        config(['security.geoip.driver' => 'ipinfo', 'security.geoip.token' => 't']);
        Http::fake(['api.ipinfo.io/lite/*' => Http::response([
            'ip' => '3.3.3.3', 'country_code' => 'DE', 'country' => 'Germany', 'as_name' => 'Hetzner Online GmbH',
        ])]);
        $user = User::factory()->create();

        $this->login($user, '3.3.3.3');
        $this->post('/logout');
        $this->login($user, '3.3.3.3');

        Http::assertSentCount(1);
        $event = LoginEvent::latest('id')->first();
        $this->assertSame('Germany', $event->country);
        $this->assertContains('hosting_network', $event->flags);
    }

    public function test_failed_burst_is_flagged(): void
    {
        $user = User::factory()->create();
        foreach (range(1, 5) as $i) {
            LoginEvent::create(['type' => 'failed', 'email' => 'x@example.com', 'ip' => '9.9.9.9', 'created_at' => now()]);
        }

        $this->login($user, '9.9.9.9');

        $this->assertContains('failed_burst', LoginEvent::latest('id')->first()->flags);
    }

    public function test_blocked_ip_gets_403(): void
    {
        IpBlock::create(['ip' => '6.6.6.6', 'reason' => 'abuse']);

        $this->withServerVariables(['REMOTE_ADDR' => '6.6.6.6'])->get('/')->assertForbidden();
        $this->withServerVariables(['REMOTE_ADDR' => '6.6.6.7'])->get('/')->assertOk();
    }

    public function test_blocked_country_cannot_sign_in(): void
    {
        config(['security.geoip.driver' => 'header', 'security.blocked_countries' => ['KP']]);
        $user = User::factory()->create();

        $this->login($user, '5.5.5.5', ['CF-IPCountry' => 'KP'])->assertForbidden();

        $this->assertGuest();
        $this->assertSame('blocked', LoginEvent::latest('id')->value('type'));
    }

    public function test_suspended_user_cannot_sign_in_and_is_signed_out(): void
    {
        $user = User::factory()->onboarded()->create();

        $this->actingAs($user)->get('/dashboard')->assertOk();
        $user->forceFill(['suspended_at' => now(), 'suspension_reason' => 'test'])->save();
        $this->get('/dashboard')->assertRedirect(route('login'));
        $this->assertGuest();

        $this->login($user, '8.8.8.8')->assertSessionHasErrors('email');
        $this->assertGuest();
    }

    public function test_last_seen_is_tracked(): void
    {
        $user = User::factory()->onboarded()->create();

        $this->actingAs($user)->get('/dashboard');

        $this->assertNotNull($user->fresh()->last_seen_at);
    }
}
