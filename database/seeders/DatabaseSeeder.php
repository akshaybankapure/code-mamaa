<?php

namespace Database\Seeders;

use App\Models\User;
use Illuminate\Database\Console\Seeds\WithoutModelEvents;
use Illuminate\Database\Seeder;

class DatabaseSeeder extends Seeder
{
    use WithoutModelEvents;

    /**
     * Seed the application's database.
     */
    public function run(): void
    {
        $this->call(ContentSeeder::class);

        // Local demo account (password: "password"). Never run the full seeder in production;
        // use `php artisan db:seed --class=ContentSeeder` there instead.
        if (! app()->isProduction()) {
            User::firstOrCreate(['email' => 'test@example.com'], [
                'name' => 'Test User',
                'password' => 'password',
                'email_verified_at' => now(),
            ]);
        }
    }
}
