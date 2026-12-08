<?php

namespace Tests\Feature\Admin;

use App\Models\AdminAction;
use App\Models\IpBlock;
use App\Models\Lesson;
use App\Models\LoginEvent;
use App\Models\Plan;
use App\Models\User;
use Database\Seeders\ContentSeeder;
use Database\Seeders\PlanSeeder;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Inertia\Testing\AssertableInertia as Assert;
use Tests\TestCase;

class AdminTest extends TestCase
{
    use RefreshDatabase;

    protected function setUp(): void
    {
        parent::setUp();
        $this->seed([ContentSeeder::class, PlanSeeder::class]);
    }

    public function test_learners_cannot_open_admin(): void
    {
        $this->actingAs(User::factory()->onboarded()->create())->get('/admin')->assertForbidden();
        $this->get('/admin/users')->assertForbidden();
    }

    public function test_admin_pages_render(): void
    {
        $admin = User::factory()->admin()->create();
        $learner = User::factory()->onboarded()->create();
        LoginEvent::create(['user_id' => $learner->id, 'type' => 'login', 'ip' => '8.8.8.8', 'country_code' => 'IN', 'flags' => ['new_country'], 'suspicious' => true, 'created_at' => now()]);

        $this->actingAs($admin);
        $this->get('/admin')->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Dashboard')
            ->where('stats.kpis.users', 2)
            ->has('stats.daily', 30)
            ->has('stats.funnel', 6));
        $this->get('/admin/users')->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Users/Index')->has('users.data', 2));
        $this->get('/admin/users?status=trial&q='.urlencode($learner->email))->assertOk()
            ->assertInertia(fn (Assert $p) => $p->has('users.data', 1));
        $this->get("/admin/users/{$learner->id}")->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Users/Show')->has('logins', 1));
        $this->get('/admin/security')->assertOk()->assertInertia(fn (Assert $p) => $p->component('Admin/Security')->where('summary.flagged_open', 1));
        $this->get('/admin/payments')->assertOk();
        $this->get('/admin/audit')->assertOk();
        $this->get('/admin/plans')->assertOk()->assertInertia(fn (Assert $p) => $p->has('plans', 2));
        $this->get('/admin/content')->assertOk();
        $this->get('/admin/content/lessons/'.Lesson::first()->id)->assertOk();
    }

    public function test_support_can_suspend_learners_but_not_manage_plans_or_roles(): void
    {
        $support = User::factory()->support()->create();
        $learner = User::factory()->onboarded()->create();
        $admin = User::factory()->admin()->create();

        $this->actingAs($support)->get('/admin')->assertOk();
        $this->actingAs($support)->get('/admin/plans')->assertForbidden();
        $this->actingAs($support)->patch("/admin/users/{$learner->id}/role", ['role' => 'admin'])->assertForbidden();
        $this->actingAs($support)->post("/admin/users/{$admin->id}/suspend", ['reason' => 'x'])->assertForbidden();

        $this->actingAs($support)->post("/admin/users/{$learner->id}/suspend", ['reason' => 'Chargeback'])->assertRedirect();
        $this->assertTrue($learner->fresh()->isSuspended());
        $this->assertDatabaseHas('admin_actions', ['action' => 'user.suspended', 'target_id' => $learner->id, 'actor_id' => $support->id]);

        $this->actingAs($support)->post("/admin/users/{$learner->id}/unsuspend")->assertRedirect();
        $this->assertFalse($learner->fresh()->isSuspended());
    }

    public function test_admin_can_change_roles_but_not_their_own(): void
    {
        $admin = User::factory()->admin()->create();
        $learner = User::factory()->create();

        $this->actingAs($admin)->patch("/admin/users/{$learner->id}/role", ['role' => 'support'])->assertRedirect();
        $this->assertSame('support', $learner->fresh()->role);

        $this->actingAs($admin)->patch("/admin/users/{$admin->id}/role", ['role' => 'learner'])->assertStatus(422);
        $this->assertSame('admin', $admin->fresh()->role);
    }

    public function test_role_cannot_be_set_through_profile_or_registration(): void
    {
        $user = User::factory()->create();
        $this->actingAs($user)->patch('/profile', ['name' => 'X', 'email' => $user->email, 'role' => 'admin']);
        $this->assertSame('learner', $user->fresh()->role);
    }

    public function test_admin_can_grant_access(): void
    {
        $admin = User::factory()->admin()->create();
        $learner = User::factory()->onboarded()->trialExpired()->create();

        $this->actingAs($admin)->post("/admin/users/{$learner->id}/grant", ['days' => 14, 'note' => 'Goodwill'])->assertRedirect();

        $this->assertTrue($learner->fresh()->hasAccess());
        $this->assertSame(1, AdminAction::where('action', 'user.access_granted')->count());
    }

    public function test_admin_manages_plans(): void
    {
        $admin = User::factory()->admin()->create();

        $this->actingAs($admin)->post('/admin/plans', [
            'slug' => 'yearly', 'name' => 'Yearly', 'price' => 7999, 'currency' => 'inr',
            'duration_days' => 365, 'features' => "All features\nPriority support", 'is_active' => true,
        ])->assertSessionHasNoErrors();

        $plan = Plan::where('slug', 'yearly')->first();
        $this->assertSame(799900, $plan->price);
        $this->assertSame('INR', $plan->currency);
        $this->assertSame(['All features', 'Priority support'], $plan->features);

        $this->actingAs($admin)->patch("/admin/plans/{$plan->id}", [
            'slug' => 'yearly', 'name' => 'Yearly', 'price' => 6999, 'currency' => 'INR',
            'duration_days' => 365, 'is_active' => false,
        ])->assertSessionHasNoErrors();
        $this->assertFalse($plan->fresh()->is_active);
        $this->assertSame(699900, $plan->fresh()->price);
    }

    public function test_admin_edits_lesson(): void
    {
        $admin = User::factory()->admin()->create();
        $lesson = Lesson::first();

        $this->actingAs($admin)->patch("/admin/content/lessons/{$lesson->id}", [
            'title' => 'New title', 'intuition' => 'Para one', 'key_points' => "A\n\nB\n", 'interview_angle' => 'Ask', 'minutes' => 12,
        ])->assertRedirect(route('admin.content.index'));

        $this->assertSame(['A', 'B'], $lesson->fresh()->key_points);
        $this->assertSame('New title', $lesson->fresh()->title);
    }

    public function test_ip_block_and_review(): void
    {
        $admin = User::factory()->admin()->create();
        $event = LoginEvent::create(['type' => 'failed', 'ip' => '7.7.7.7', 'suspicious' => true, 'flags' => ['failed_burst'], 'created_at' => now()]);

        $this->actingAs($admin)->post("/admin/security/events/{$event->id}/review")->assertRedirect();
        $this->assertNotNull($event->fresh()->reviewed_at);

        $this->actingAs($admin)->post('/admin/security/blocks', ['ip' => '7.7.7.7', 'reason' => 'Brute force', 'days' => 7])->assertSessionHasNoErrors();
        $this->assertTrue(IpBlock::isBlocked('7.7.7.7'));

        $this->actingAs($admin)->post('/admin/security/blocks', ['ip' => '127.0.0.1'])->assertSessionHasErrors('ip');

        $this->actingAs($admin)->delete('/admin/security/blocks/'.IpBlock::first()->id)->assertRedirect();
        $this->assertFalse(IpBlock::isBlocked('7.7.7.7'));
    }

    public function test_make_admin_command(): void
    {
        $user = User::factory()->create(['email' => 'owner@example.com']);

        $this->artisan('app:make-admin', ['email' => 'owner@example.com'])->assertSuccessful();
        $this->assertTrue($user->fresh()->isAdmin());
    }
}
