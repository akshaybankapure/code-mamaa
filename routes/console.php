<?php

use App\Models\AdminAction;
use App\Models\LoginEvent;
use App\Models\User;
use Illuminate\Foundation\Inspiring;
use Illuminate\Support\Facades\Artisan;
use Illuminate\Support\Facades\Schedule;

Artisan::command('inspire', function () {
    $this->comment(Inspiring::quote());
})->purpose('Display an inspiring quote');

Artisan::command('app:make-admin {email} {--role=admin}', function (string $email) {
    $role = $this->option('role');
    if (! array_key_exists($role, User::ROLES)) {
        $this->error('Role must be one of: '.implode(', ', array_keys(User::ROLES)));

        return 1;
    }

    $user = User::where('email', strtolower($email))->first();
    if (! $user) {
        $this->error("No account with email {$email}. Register it in the app first.");

        return 1;
    }

    $user->forceFill(['role' => $role])->save();
    AdminAction::record('user.role_changed', $user, ['to' => $role, 'via' => 'console']);
    $this->info("{$user->email} is now {$role}.");

    return 0;
})->purpose('Give an existing account the admin (or support) role');

Artisan::command('security:prune', function () {
    $deleted = LoginEvent::where('created_at', '<', now()->subDays(config('security.retention_days')))->delete();
    $this->info("Deleted {$deleted} old login events.");
})->purpose('Delete login events older than SECURITY_RETENTION_DAYS');

// Shared hosting: add one cron entry, `* * * * * php /path/to/artisan schedule:run`, or run this by hand.
Schedule::command('security:prune')->daily();
