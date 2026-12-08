<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Plan;
use App\Models\User;
use App\Services\Billing\BillingService;
use App\Services\Learning\ReadinessService;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\DB;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

class UserController extends Controller
{
    public function index(Request $request): Response
    {
        $filters = $request->validate([
            'q' => ['nullable', 'string', 'max:100'],
            'status' => ['nullable', Rule::in(['trial', 'paid', 'expired', 'suspended'])],
            'role' => ['nullable', Rule::in(array_keys(User::ROLES))],
        ]);

        $users = User::query()
            ->when($filters['q'] ?? null, function ($q, $term) {
                $q->where(fn ($w) => $w->where('email', 'like', "%{$term}%")
                    ->orWhere('name', 'like', "%{$term}%")
                    ->orWhere('last_login_ip', $term));
            })
            ->when($filters['role'] ?? null, fn ($q, $role) => $q->where('role', $role))
            ->when($filters['status'] ?? null, function ($q, $status) {
                $paid = fn ($s) => $s->active();
                match ($status) {
                    'suspended' => $q->whereNotNull('suspended_at'),
                    'paid' => $q->whereHas('subscriptions', $paid),
                    'trial' => $q->where('trial_ends_at', '>', now())->whereDoesntHave('subscriptions', $paid),
                    'expired' => $q->where(fn ($w) => $w->whereNull('trial_ends_at')->orWhere('trial_ends_at', '<=', now()))
                        ->whereDoesntHave('subscriptions', $paid),
                };
            })
            ->withExists(['subscriptions as is_paid' => fn ($s) => $s->active()])
            ->latest()
            ->paginate(25)
            ->withQueryString()
            ->through(fn (User $u) => [
                'id' => $u->id,
                'name' => $u->name,
                'email' => $u->email,
                'role' => $u->role,
                'target_role' => config("learning.roles.{$u->target_role}"),
                'access' => $this->accessLabel($u),
                'country_code' => $u->country_code,
                'last_seen' => $u->last_seen_at?->diffForHumans(),
                'joined' => $u->created_at->toDateString(),
            ]);

        return Inertia::render('Admin/Users/Index', [
            'users' => $users,
            'filters' => $filters + ['q' => null, 'status' => null, 'role' => null],
            'roles' => User::ROLES,
        ]);
    }

    public function show(Request $request, User $user, BillingService $billing, ReadinessService $readiness): Response
    {
        return Inertia::render('Admin/Users/Show', [
            'member' => [
                'id' => $user->id,
                'name' => $user->name,
                'email' => $user->email,
                'verified' => $user->email_verified_at !== null,
                'role' => $user->role,
                'target_role' => config("learning.roles.{$user->target_role}"),
                'seniority' => config("learning.seniorities.{$user->seniority}"),
                'interview_date' => $user->interview_date?->toDateString(),
                'joined' => $user->created_at->toDateTimeString(),
                'last_login' => $user->last_login_at?->toDateTimeString(),
                'last_login_ip' => $user->last_login_ip,
                'country_code' => $user->country_code,
                'last_seen' => $user->last_seen_at?->diffForHumans(),
                'suspended_at' => $user->suspended_at?->toDateTimeString(),
                'suspension_reason' => $user->suspension_reason,
            ],
            'access' => $billing->status($user),
            'readiness' => $user->isOnboarded() ? $readiness->forUser($user)['overall'] : null,
            'activity' => [
                'assessments' => $user->assessments()->where('status', 'completed')->count(),
                'practice' => $user->practiceAttempts()->count(),
                'mocks' => $user->mockInterviews()->where('status', 'completed')->count(),
            ],
            'payments' => $user->payments()->with('plan')->latest()->take(20)->get()->map->toRow(),
            'logins' => $user->loginEvents()->latest('created_at')->latest('id')->take(30)->get()->map->toRow(),
            'audit' => AdminAction::with('actor')->where('target_type', 'User')->where('target_id', $user->id)
                ->latest('created_at')->take(20)->get()->map->toRow(),
            'roles' => User::ROLES,
            'plans' => Plan::orderBy('sort_order')->get(['id', 'name', 'duration_days']),
            'can' => [
                'manage' => $request->user()->isAdmin(),
                'suspend' => $request->user()->id !== $user->id && ($request->user()->isAdmin() || ! $user->isStaff()),
            ],
        ]);
    }

    public function suspend(Request $request, User $user): RedirectResponse
    {
        $this->guardTarget($request, $user);
        $data = $request->validate(['reason' => ['required', 'string', 'max:255']]);

        $user->forceFill(['suspended_at' => now(), 'suspension_reason' => $data['reason']])->save();

        // Sign the account out everywhere (database session driver).
        if (config('session.driver') === 'database') {
            DB::table(config('session.table', 'sessions'))->where('user_id', $user->id)->delete();
        }

        AdminAction::record('user.suspended', $user, ['reason' => $data['reason']]);

        return back()->with('status', "{$user->name} has been suspended and signed out.");
    }

    public function unsuspend(Request $request, User $user): RedirectResponse
    {
        $this->guardTarget($request, $user);

        $user->forceFill(['suspended_at' => null, 'suspension_reason' => null])->save();
        AdminAction::record('user.unsuspended', $user);

        return back()->with('status', "{$user->name} can sign in again.");
    }

    public function role(Request $request, User $user): RedirectResponse
    {
        $data = $request->validate(['role' => ['required', Rule::in(array_keys(User::ROLES))]]);

        abort_if($request->user()->id === $user->id, 422, 'You cannot change your own role.');

        $old = $user->role;
        $user->forceFill(['role' => $data['role']])->save();
        AdminAction::record('user.role_changed', $user, ['from' => $old, 'to' => $data['role']]);

        return back()->with('status', "Role changed to {$data['role']}.");
    }

    public function grant(Request $request, User $user, BillingService $billing): RedirectResponse
    {
        $data = $request->validate([
            'days' => ['required', 'integer', 'min:1', 'max:730'],
            'plan_id' => ['nullable', 'exists:plans,id'],
            'note' => ['nullable', 'string', 'max:255'],
        ]);

        $sub = $billing->extend($user, $data['days'], isset($data['plan_id']) ? Plan::find($data['plan_id']) : null, 'grant');
        AdminAction::record('user.access_granted', $user, [
            'days' => $data['days'],
            'until' => $sub->ends_at->toDateString(),
            'note' => $data['note'] ?? null,
        ]);

        return back()->with('status', "Granted {$data['days']} days of access (until {$sub->ends_at->toDateString()}).");
    }

    private function guardTarget(Request $request, User $user): void
    {
        abort_if($request->user()->id === $user->id, 422, 'You cannot suspend your own account.');
        // Support staff cannot act on other staff.
        abort_if(! $request->user()->isAdmin() && $user->isStaff(), 403);
    }

    private function accessLabel(User $u): string
    {
        return match (true) {
            $u->isSuspended() => 'suspended',
            $u->isStaff() => 'staff',
            (bool) $u->is_paid => 'paid',
            $u->onTrial() => 'trial',
            default => 'expired',
        };
    }
}
