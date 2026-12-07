<?php

namespace App\Http\Controllers;

use App\Services\Learning\PlanService;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class PlanController extends Controller
{
    public function __invoke(Request $request, PlanService $plan): Response
    {
        $user = $request->user();

        return Inertia::render('Plan', [
            'role' => config("learning.roles.{$user->target_role}"),
            'hasAssessment' => (bool) $user->latestCompletedAssessment(),
            'plan' => $plan->build($user),
        ]);
    }
}
