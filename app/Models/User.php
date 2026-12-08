<?php

namespace App\Models;

// use Illuminate\Contracts\Auth\MustVerifyEmail;
use Database\Factories\UserFactory;
use Illuminate\Database\Eloquent\Attributes\Fillable;
use Illuminate\Database\Eloquent\Attributes\Hidden;
use Illuminate\Database\Eloquent\Factories\HasFactory;
use Illuminate\Database\Eloquent\Relations\HasMany;
use Illuminate\Foundation\Auth\User as Authenticatable;
use Illuminate\Notifications\Notifiable;

#[Fillable(['name', 'email', 'password', 'target_role', 'seniority', 'interview_date', 'hours_per_week', 'onboarded_at', 'trial_ends_at'])]
#[Hidden(['password', 'remember_token'])]
class User extends Authenticatable
{
    /** @use HasFactory<UserFactory> */
    use HasFactory, Notifiable;

    /**
     * Get the attributes that should be cast.
     *
     * @return array<string, string>
     */
    protected function casts(): array
    {
        return [
            'email_verified_at' => 'datetime',
            'password' => 'hashed',
            'interview_date' => 'date',
            'onboarded_at' => 'datetime',
            'trial_ends_at' => 'datetime',
            'suspended_at' => 'datetime',
            'last_login_at' => 'datetime',
            'last_seen_at' => 'datetime',
        ];
    }

    public const ROLES = ['learner' => 'Learner', 'support' => 'Support', 'admin' => 'Admin'];

    public function isAdmin(): bool
    {
        return $this->role === 'admin';
    }

    /** Staff can open the admin area; only admins can change roles, plans and content. */
    public function isStaff(): bool
    {
        return in_array($this->role, ['admin', 'support'], true);
    }

    public function isSuspended(): bool
    {
        return $this->suspended_at !== null;
    }

    public function onTrial(): bool
    {
        return $this->trial_ends_at !== null && $this->trial_ends_at->isFuture();
    }

    public function activeSubscription(): ?Subscription
    {
        return $this->subscriptions()->active()->with('plan')->orderByDesc('ends_at')->first();
    }

    /** Whether the learner can use paid features right now. */
    public function hasAccess(): bool
    {
        if (! config('billing.enforce') || $this->isStaff()) {
            return true;
        }

        return $this->onTrial() || $this->subscriptions()->active()->exists();
    }

    public function subscriptions(): HasMany
    {
        return $this->hasMany(Subscription::class);
    }

    public function payments(): HasMany
    {
        return $this->hasMany(Payment::class);
    }

    public function loginEvents(): HasMany
    {
        return $this->hasMany(LoginEvent::class);
    }

    public function isOnboarded(): bool
    {
        return $this->onboarded_at !== null;
    }

    public function assessments(): HasMany
    {
        return $this->hasMany(Assessment::class);
    }

    public function masteries(): HasMany
    {
        return $this->hasMany(SkillMastery::class);
    }

    public function dsaSubmissions(): HasMany
    {
        return $this->hasMany(DsaSubmission::class);
    }

    public function practiceAttempts(): HasMany
    {
        return $this->hasMany(PracticeAttempt::class);
    }

    public function mockInterviews(): HasMany
    {
        return $this->hasMany(MockInterview::class);
    }

    public function latestCompletedAssessment(): ?Assessment
    {
        return $this->assessments()->where('status', 'completed')->latest('completed_at')->first();
    }
}
