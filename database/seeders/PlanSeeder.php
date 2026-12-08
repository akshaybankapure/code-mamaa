<?php

namespace Database\Seeders;

use App\Models\Plan;
use Illuminate\Database\Seeder;

/** Creates the default plans once. Safe to re-run: existing plans are left as edited in the admin. */
class PlanSeeder extends Seeder
{
    public function run(): void
    {
        foreach (config('billing.default_plans') as $plan) {
            Plan::firstOrCreate(['slug' => $plan['slug']], $plan);
        }
    }
}
