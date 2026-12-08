<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up(): void
    {
        Schema::create('dsa_problems', function (Blueprint $table) {
            $table->id();
            $table->string('slug', 96)->unique();
            $table->string('title');
            $table->unsignedTinyInteger('difficulty'); // 1 easy, 2 medium, 3 hard
            $table->json('topics');
            $table->text('statement'); // markdown-lite: paragraphs, `code`, **bold**, bullet lines
            $table->json('constraints')->nullable();
            $table->json('hints')->nullable();
            $table->text('approach')->nullable(); // shown after solving
            $table->string('mode', 16)->default('function'); // function | stdio
            $table->string('entry', 64)->nullable(); // function / method name in function mode
            $table->string('compare', 16)->default('json'); // json | json-unordered | trimmed | exact
            $table->json('signature')->nullable(); // {params: [[name, type]], returns: type}, used to generate starters
            $table->json('starters'); // {language: code}
            $table->boolean('is_published')->default(false);
            $table->unsignedSmallInteger('position')->default(0);
            $table->timestamps();
            $table->index(['is_published', 'difficulty']);
        });

        Schema::create('dsa_test_cases', function (Blueprint $table) {
            $table->id();
            $table->foreignId('dsa_problem_id')->constrained()->cascadeOnDelete();
            $table->mediumText('input'); // function mode: JSON array of arguments. stdio mode: stdin
            $table->mediumText('expected');
            $table->boolean('is_sample')->default(false); // samples are shown and used by "Run"; the rest only on "Submit"
            $table->unsignedSmallInteger('position')->default(0);
            $table->timestamps();
            $table->index(['dsa_problem_id', 'is_sample']);
        });

        Schema::create('dsa_submissions', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->constrained()->cascadeOnDelete();
            $table->foreignId('dsa_problem_id')->constrained()->cascadeOnDelete();
            $table->string('language', 16);
            $table->mediumText('code');
            $table->string('status', 32); // runner verdict: accepted | wrong_answer | runtime_error | ...
            $table->unsignedSmallInteger('passed');
            $table->unsignedSmallInteger('total');
            $table->unsignedInteger('runtime_ms')->nullable();
            $table->timestamps();
            $table->index(['user_id', 'dsa_problem_id', 'status']);
            $table->index(['user_id', 'created_at']);
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('dsa_submissions');
        Schema::dropIfExists('dsa_test_cases');
        Schema::dropIfExists('dsa_problems');
    }
};
