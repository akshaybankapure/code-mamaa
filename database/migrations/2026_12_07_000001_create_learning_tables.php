<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up(): void
    {
        Schema::table('users', function (Blueprint $table) {
            $table->string('target_role', 32)->nullable()->after('email');
            $table->string('seniority', 16)->nullable()->after('target_role');
            $table->date('interview_date')->nullable()->after('seniority');
            $table->unsignedTinyInteger('hours_per_week')->nullable()->after('interview_date');
            $table->timestamp('onboarded_at')->nullable()->after('hours_per_week');
        });

        // Content: tracks > skills > lessons / questions.
        Schema::create('tracks', function (Blueprint $table) {
            $table->id();
            $table->string('slug', 64)->unique();
            $table->string('name');
            $table->text('description');
            $table->unsignedSmallInteger('position')->default(0);
            $table->timestamps();
        });

        Schema::create('skills', function (Blueprint $table) {
            $table->id();
            $table->foreignId('track_id')->constrained()->cascadeOnDelete();
            $table->string('slug', 64)->unique();
            $table->string('name');
            $table->text('summary');
            $table->unsignedSmallInteger('position')->default(0);
            $table->timestamps();
        });

        // How much each skill matters in interviews for each target role (0-5).
        Schema::create('role_skill_weights', function (Blueprint $table) {
            $table->id();
            $table->string('role', 32);
            $table->foreignId('skill_id')->constrained()->cascadeOnDelete();
            $table->unsignedTinyInteger('weight');
            $table->unique(['role', 'skill_id']);
        });

        Schema::create('lessons', function (Blueprint $table) {
            $table->id();
            $table->foreignId('skill_id')->constrained()->cascadeOnDelete();
            $table->string('title');
            $table->text('intuition');
            $table->text('key_points');
            $table->text('interview_angle');
            $table->unsignedSmallInteger('minutes')->default(10);
            $table->timestamps();
        });

        Schema::create('questions', function (Blueprint $table) {
            $table->id();
            $table->foreignId('skill_id')->constrained()->cascadeOnDelete();
            $table->string('type', 16); // mcq | explain
            $table->unsignedTinyInteger('difficulty'); // 1 easy, 2 medium, 3 hard
            $table->text('prompt');
            $table->json('options')->nullable();
            $table->unsignedTinyInteger('answer_index')->nullable();
            $table->text('explanation')->nullable();
            $table->json('rubric')->nullable(); // key points a strong answer covers
            $table->timestamps();
            $table->index(['skill_id', 'type', 'difficulty']);
        });

        // Learner state.
        Schema::create('assessments', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->constrained()->cascadeOnDelete();
            $table->string('role', 32);
            $table->string('status', 16)->default('in_progress');
            $table->unsignedSmallInteger('question_count');
            $table->timestamp('completed_at')->nullable();
            $table->timestamps();
        });

        Schema::create('assessment_answers', function (Blueprint $table) {
            $table->id();
            $table->foreignId('assessment_id')->constrained()->cascadeOnDelete();
            $table->foreignId('question_id')->constrained()->cascadeOnDelete();
            $table->unsignedTinyInteger('selected_index')->nullable();
            $table->boolean('is_correct');
            $table->timestamps();
            $table->unique(['assessment_id', 'question_id']);
        });

        Schema::create('skill_masteries', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->constrained()->cascadeOnDelete();
            $table->foreignId('skill_id')->constrained()->cascadeOnDelete();
            $table->unsignedTinyInteger('mastery'); // 0-100
            $table->unsignedSmallInteger('evidence')->default(0); // number of graded signals
            $table->timestamp('last_practiced_at')->nullable();
            $table->timestamps();
            $table->unique(['user_id', 'skill_id']);
        });

        Schema::create('practice_attempts', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->constrained()->cascadeOnDelete();
            $table->foreignId('question_id')->constrained()->cascadeOnDelete();
            $table->string('source', 16); // practice | lesson_check
            $table->text('answer');
            $table->unsignedTinyInteger('score'); // 0-100
            $table->json('feedback')->nullable();
            $table->timestamps();
            $table->index(['user_id', 'created_at']);
        });

        Schema::create('mock_interviews', function (Blueprint $table) {
            $table->id();
            $table->foreignId('user_id')->constrained()->cascadeOnDelete();
            $table->string('round_type', 32);
            $table->string('status', 16)->default('in_progress');
            $table->unsignedTinyInteger('score')->nullable();
            $table->json('scorecard')->nullable();
            $table->json('question_ids')->nullable(); // used by the offline interviewer
            $table->timestamp('completed_at')->nullable();
            $table->timestamps();
            $table->index(['user_id', 'round_type', 'status']);
        });

        Schema::create('mock_messages', function (Blueprint $table) {
            $table->id();
            $table->foreignId('mock_interview_id')->constrained()->cascadeOnDelete();
            $table->string('role', 16); // interviewer | candidate
            $table->text('content');
            $table->timestamps();
        });
    }

    public function down(): void
    {
        foreach (['mock_messages', 'mock_interviews', 'practice_attempts', 'skill_masteries', 'assessment_answers', 'assessments', 'questions', 'lessons', 'role_skill_weights', 'skills', 'tracks'] as $t) {
            Schema::dropIfExists($t);
        }
        Schema::table('users', function (Blueprint $table) {
            $table->dropColumn(['target_role', 'seniority', 'interview_date', 'hours_per_week', 'onboarded_at']);
        });
    }
};
