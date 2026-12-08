<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Models\AdminAction;
use Inertia\Inertia;
use Inertia\Response;

class AuditController extends Controller
{
    public function __invoke(): Response
    {
        return Inertia::render('Admin/Audit', [
            'actions' => AdminAction::with('actor:id,name')->latest('created_at')->latest('id')
                ->paginate(50)->through(fn ($e) => $e->toRow()),
        ]);
    }
}
