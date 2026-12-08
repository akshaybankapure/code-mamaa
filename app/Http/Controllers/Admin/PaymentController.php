<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\Payment;
use Illuminate\Http\Request;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

class PaymentController extends Controller
{
    public function index(Request $request): Response
    {
        $filters = $request->validate([
            'status' => ['nullable', Rule::in(['created', 'paid', 'failed', 'refunded'])],
        ]);

        return Inertia::render('Admin/Payments', [
            'payments' => Payment::with(['plan', 'user:id,name,email'])
                ->when($filters['status'] ?? null, fn ($q, $s) => $q->where('status', $s))
                ->latest()
                ->paginate(30)
                ->withQueryString()
                ->through(fn (Payment $p) => $p->toRow() + [
                    'user' => $p->user ? ['id' => $p->user->id, 'name' => $p->user->name, 'email' => $p->user->email] : null,
                    'country_code' => $p->country_code,
                    'ip' => $p->ip,
                ]),
            'filters' => ['status' => $filters['status'] ?? null],
        ]);
    }
}
