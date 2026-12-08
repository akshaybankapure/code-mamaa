<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use App\Models\Plan;
use App\Support\Money;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

class PlanController extends Controller
{
    public function index(): Response
    {
        return Inertia::render('Admin/Plans', [
            'plans' => Plan::orderBy('sort_order')->orderBy('id')->withCount(['payments' => fn ($q) => $q->where('status', 'paid')])->get()
                ->map(fn (Plan $p) => [
                    'id' => $p->id,
                    'slug' => $p->slug,
                    'name' => $p->name,
                    'description' => $p->description,
                    'price' => $p->price / 100,
                    'price_label' => Money::format($p->price, $p->currency),
                    'currency' => $p->currency,
                    'duration_days' => $p->duration_days,
                    'features' => implode("\n", $p->features ?? []),
                    'is_active' => $p->is_active,
                    'sort_order' => $p->sort_order,
                    'sales' => $p->payments_count,
                ]),
        ]);
    }

    public function store(Request $request): RedirectResponse
    {
        $plan = Plan::create($this->validated($request));
        AdminAction::record('plan.created', $plan, ['name' => $plan->name, 'price' => $plan->price]);

        return back()->with('status', "Plan \"{$plan->name}\" created.");
    }

    public function update(Request $request, Plan $plan): RedirectResponse
    {
        $data = $this->validated($request, $plan);
        $changes = array_keys(array_diff_assoc(
            array_map(fn ($v) => is_array($v) ? json_encode($v) : (string) $v, $data),
            array_map(fn ($v) => is_array($v) ? json_encode($v) : (string) $v, $plan->only(array_keys($data))),
        ));

        $plan->update($data);
        AdminAction::record('plan.updated', $plan, ['fields' => $changes]);

        return back()->with('status', "Plan \"{$plan->name}\" saved.");
    }

    private function validated(Request $request, ?Plan $plan = null): array
    {
        $data = $request->validate([
            'slug' => ['required', 'alpha_dash', 'max:64', Rule::unique('plans', 'slug')->ignore($plan?->id)],
            'name' => ['required', 'string', 'max:100'],
            'description' => ['nullable', 'string', 'max:255'],
            'price' => ['required', 'numeric', 'min:1', 'max:1000000'],
            'currency' => ['required', 'string', 'size:3'],
            'duration_days' => ['required', 'integer', 'min:1', 'max:1095'],
            'features' => ['nullable', 'string', 'max:2000'],
            'is_active' => ['boolean'],
            'sort_order' => ['nullable', 'integer', 'min:0', 'max:1000'],
        ]);

        return [
            'slug' => $data['slug'],
            'name' => $data['name'],
            'description' => $data['description'] ?? null,
            'price' => (int) round($data['price'] * 100),
            'currency' => strtoupper($data['currency']),
            'duration_days' => (int) $data['duration_days'],
            'features' => array_values(array_filter(array_map('trim', explode("\n", (string) ($data['features'] ?? ''))))),
            'is_active' => (bool) ($data['is_active'] ?? false),
            'sort_order' => (int) ($data['sort_order'] ?? 0),
        ];
    }
}
