<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\IpBlock;
use App\Models\LoginEvent;
use App\Services\Security\LoginMonitor;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

class SecurityController extends Controller
{
    public function index(Request $request): Response
    {
        $filters = $request->validate([
            'view' => ['nullable', Rule::in(['flagged', 'all', 'failed'])],
            'q' => ['nullable', 'string', 'max:100'],
        ]);
        $view = $filters['view'] ?? 'flagged';

        $events = LoginEvent::with('user:id,name,email')
            ->when($view === 'flagged', fn ($q) => $q->where('suspicious', true)->whereNull('reviewed_at'))
            ->when($view === 'failed', fn ($q) => $q->where('type', 'failed'))
            ->when($filters['q'] ?? null, fn ($q, $term) => $q->where(fn ($w) => $w
                ->where('ip', $term)->orWhere('email', 'like', "%{$term}%")->orWhere('country_code', strtoupper($term))))
            ->latest('created_at')->latest('id')
            ->paginate(40)->withQueryString()->through(fn ($e) => $e->toRow());

        $since = now()->subDays(7);

        return Inertia::render('Admin/Security', [
            'events' => $events,
            'filters' => ['view' => $view, 'q' => $filters['q'] ?? null],
            'flagLabels' => LoginMonitor::FLAG_LABELS,
            'summary' => [
                'logins_7d' => LoginEvent::where('type', 'login')->where('created_at', '>=', $since)->count(),
                'failed_7d' => LoginEvent::where('type', 'failed')->where('created_at', '>=', $since)->count(),
                'flagged_open' => LoginEvent::where('suspicious', true)->whereNull('reviewed_at')->count(),
                'blocked_ips' => IpBlock::count(),
            ],
            'topFailedIps' => LoginEvent::where('type', 'failed')->where('created_at', '>=', $since)
                ->selectRaw('ip, max(country_code) as country_code, count(*) as attempts')
                ->groupBy('ip')->orderByDesc('attempts')->limit(8)->get(),
            'blocks' => IpBlock::latest()->get()->map(fn ($b) => [
                'id' => $b->id,
                'ip' => $b->ip,
                'reason' => $b->reason,
                'expires' => $b->expires_at?->toDateTimeString(),
                'created' => $b->created_at->toDateString(),
            ]),
            'geoDriver' => config('security.geoip.driver'),
        ]);
    }

    public function review(LoginEvent $event): RedirectResponse
    {
        $event->update(['reviewed_at' => now()]);
        AdminAction::record('security.event_reviewed', $event, ['ip' => $event->ip, 'flags' => $event->flags]);

        return back();
    }

    public function block(Request $request): RedirectResponse
    {
        $data = $request->validate([
            'ip' => ['required', 'ip', Rule::notIn([$request->ip()])],
            'reason' => ['nullable', 'string', 'max:255'],
            'days' => ['nullable', 'integer', 'min:1', 'max:3650'],
        ], ['ip.not_in' => 'That is your own current IP address.']);

        $block = IpBlock::updateOrCreate(['ip' => $data['ip']], [
            'reason' => $data['reason'] ?? null,
            'created_by' => $request->user()->id,
            'expires_at' => isset($data['days']) ? now()->addDays($data['days']) : null,
        ]);
        AdminAction::record('security.ip_blocked', $block, ['ip' => $block->ip, 'days' => $data['days'] ?? null]);

        return back()->with('status', "{$block->ip} is blocked.");
    }

    public function unblock(IpBlock $block): RedirectResponse
    {
        $block->delete();
        AdminAction::record('security.ip_unblocked', null, ['ip' => $block->ip]);

        return back()->with('status', "{$block->ip} is unblocked.");
    }
}
