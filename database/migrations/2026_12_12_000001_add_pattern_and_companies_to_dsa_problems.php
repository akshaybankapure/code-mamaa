<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up(): void
    {
        Schema::table('dsa_problems', function (Blueprint $table) {
            $table->string('pattern', 48)->nullable()->after('difficulty'); // key in config('dsa.patterns')
            $table->json('companies')->nullable()->after('topics');
            $table->index('pattern');
        });
    }

    public function down(): void
    {
        Schema::table('dsa_problems', function (Blueprint $table) {
            $table->dropIndex(['pattern']);
            $table->dropColumn(['pattern', 'companies']);
        });
    }
};
