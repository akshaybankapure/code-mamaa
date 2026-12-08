<?php

return [
    // Free trial length for new accounts, in days. 0 disables the trial.
    'trial_days' => (int) env('BILLING_TRIAL_DAYS', 7),

    // When false, every signed-in learner has full access (useful before payments go live).
    'enforce' => (bool) env('BILLING_ENFORCE', true),

    // Active gateway: razorpay | stripe | fake. "fake" completes payments instantly
    // and is refused when APP_ENV=production.
    'gateway' => env('BILLING_GATEWAY', 'fake'),

    'razorpay' => [
        'key_id' => env('RAZORPAY_KEY_ID'),
        'key_secret' => env('RAZORPAY_KEY_SECRET'),
        'webhook_secret' => env('RAZORPAY_WEBHOOK_SECRET'),
        'api' => 'https://api.razorpay.com/v1',
    ],

    'stripe' => [
        'secret' => env('STRIPE_SECRET'),
        'webhook_secret' => env('STRIPE_WEBHOOK_SECRET'),
        'api' => 'https://api.stripe.com/v1',
    ],

    // Plans created by `php artisan db:seed --class=PlanSeeder`. Edit them later in Admin > Plans.
    // ASSUMPTION: placeholder prices, to be set by the owner.
    'default_plans' => [
        ['slug' => 'monthly', 'name' => 'Monthly', 'description' => 'Full access for 30 days.', 'price' => 99900, 'currency' => 'INR', 'duration_days' => 30, 'sort_order' => 1,
            'features' => ['Adaptive skill assessment', 'Personal weekly plan', 'Unlimited practice', 'Unlimited mock interviews']],
        ['slug' => 'quarterly', 'name' => '3 months', 'description' => 'Best for an interview in the next quarter.', 'price' => 249900, 'currency' => 'INR', 'duration_days' => 90, 'sort_order' => 2,
            'features' => ['Everything in Monthly', 'Save about 17%']],
    ],
];
