<?php

namespace App\Http\Controllers;

use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Validation\Rule;
use Inertia\Inertia;
use Inertia\Response;

class OnboardingController extends Controller
{
    public function show(Request $request): Response
    {
        $user = $request->user();

        return Inertia::render('Onboarding', [
            'roles' => config('learning.roles'),
            'seniorities' => config('learning.seniorities'),
            'profile' => [
                'target_role' => $user->target_role,
                'seniority' => $user->seniority,
                'interview_date' => $user->interview_date?->toDateString(),
                'hours_per_week' => $user->hours_per_week,
            ],
            'isEditing' => $user->isOnboarded(),
        ]);
    }

    public function store(Request $request): RedirectResponse
    {
        $data = $request->validate([
            'target_role' => ['required', Rule::in(array_keys(config('learning.roles')))],
            'seniority' => ['required', Rule::in(array_keys(config('learning.seniorities')))],
            'interview_date' => ['nullable', 'date', 'after_or_equal:today'],
            'hours_per_week' => ['required', 'integer', 'min:1', 'max:60'],
        ]);

        $user = $request->user();
        $firstTime = ! $user->isOnboarded();
        $user->update($data + ['onboarded_at' => $user->onboarded_at ?? now()]);

        return $firstTime && ! $user->latestCompletedAssessment()
            ? redirect()->route('dashboard')->with('status', 'Profile saved. Next: take the skill assessment.')
            : redirect()->route('dashboard')->with('status', 'Profile updated. Your plan has been recalculated.');
    }
}
