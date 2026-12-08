<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up(): void
    {
        Schema::table('users', function (Blueprint $table) {
            $table->string('role', 16)->default('learner')->after('email')->index(); // learner | support | admin
            $table->timestamp('trial_ends_at')->nullable()->after('onboarded_at');
            $table->timestamp('suspended_at')->nullable()->after('trial_ends_at');
            $table->string('suspension_reason')->nullable()->after('suspended_at');
            $table->timestamp('last_login_at')->nullable()->after('suspension_reason');
            $table->string('last_login_ip', 45)->nullable()->after('last_login_at');
            $table->char('country_code', 2)->nullable()->after('last_login_ip');
            $table->timestamp('last_seen_at')->nullable()->after('country_code')->index();
        });

        // Existing accounts get a fresh trial so nobody is locked out on deploy.
        DB::table('users')->whereNull('trial_ends_at')->update([
            'trial_ends_at' => now()->addDays((int) config('billing.trial_days', 7)),
        ]);

        Schema::create('plans', function (Blueprint $table) {
            $table->id();
            $table->string('slug', 64)->unique();
            $table->string('name');
            $table->string('description')->nullable();
            $table->unsignedInteger('price'); // minor units (paise / cents)
            $table->char('currency', 3)->default('INR');
            $table->unsignedSmallInteger('duration_days'); // access granted per purchase
            $table->json('features')->nullable();
            $table->boolean('is_active')->default(true);
            $table->unsignedSmallInteger('sort_order')->default(0);
            $table->timestamps();
        });

        Schema::create('subscriptions', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->constrained()->cascadeOnDelete();
            $table->foreignId('plan_id')->nullable()->constrained()->nullOnDelete();
            $table->string('source', 16); // payment | grant
            $table->timestamp('starts_at');
            $table->timestamp('ends_at')->index();
            $table->timestamp('cancelled_at')->nullable();
            $table->timestamps();
            $table->index(['user_id', 'ends_at']);
        });

        Schema::create('payments', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->constrained()->cascadeOnDelete();
            $table->foreignId('plan_id')->nullable()->constrained()->nullOnDelete();
            $table->foreignId('subscription_id')->nullable()->constrained()->nullOnDelete();
            $table->string('gateway', 16);
            $table->string('gateway_order_id')->nullable()->index();
            $table->string('gateway_payment_id')->nullable();
            $table->unsignedInteger('amount');
            $table->char('currency', 3);
            $table->string('status', 16)->default('created')->index(); // created | paid | failed | refunded
            $table->string('ip', 45)->nullable();
            $table->char('country_code', 2)->nullable();
            $table->timestamp('paid_at')->nullable()->index();
            $table->timestamps();
        });

        Schema::create('login_events', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->nullable()->constrained()->cascadeOnDelete();
            $table->string('type', 16); // login | failed | register | blocked
            $table->string('email')->nullable();
            $table->string('ip', 45)->index();
            $table->string('user_agent', 255)->nullable();
            $table->char('country_code', 2)->nullable()->index();
            $table->string('country', 64)->nullable();
            $table->string('asn_name', 128)->nullable();
            $table->json('flags')->nullable();
            $table->boolean('suspicious')->default(false)->index();
            $table->timestamp('reviewed_at')->nullable();
            $table->timestamp('created_at')->index();
            $table->index(['user_id', 'created_at']);
        });

        Schema::create('ip_blocks', function (Blueprint $table) {
            $table->id();
            $table->string('ip', 45)->unique();
            $table->string('reason')->nullable();
            $table->foreignId('created_by')->nullable()->constrained('users')->nullOnDelete();
            $table->timestamp('expires_at')->nullable();
            $table->timestamps();
        });

        Schema::create('admin_actions', function (Blueprint $table) {
            $table->id();
            $table->foreignId('actor_id')->nullable()->constrained('users')->nullOnDelete();
            $table->string('action', 64);
            $table->string('target_type', 32)->nullable();
            $table->unsignedBigInteger('target_id')->nullable();
            $table->json('meta')->nullable();
            $table->string('ip', 45)->nullable();
            $table->timestamp('created_at')->index();
            $table->index(['target_type', 'target_id']);
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('admin_actions');
        Schema::dropIfExists('ip_blocks');
        Schema::dropIfExists('login_events');
        Schema::dropIfExists('payments');
        Schema::dropIfExists('subscriptions');
        Schema::dropIfExists('plans');

        Schema::table('users', function (Blueprint $table) {
            $table->dropIndex(['role']);
            $table->dropIndex(['last_seen_at']);
            $table->dropColumn([
                'role', 'trial_ends_at', 'suspended_at', 'suspension_reason',
                'last_login_at', 'last_login_ip', 'country_code', 'last_seen_at',
            ]);
        });
    }
};
