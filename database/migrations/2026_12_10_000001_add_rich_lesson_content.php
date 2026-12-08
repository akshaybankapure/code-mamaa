<?php

use App\Services\Content\LessonBlocks;
use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up(): void
    {
        Schema::table('lessons', function (Blueprint $table) {
            $table->json('blocks')->nullable()->after('title');
            $table->json('draft')->nullable()->after('blocks');
            $table->timestamp('draft_updated_at')->nullable()->after('draft');
            $table->timestamp('published_at')->nullable()->after('draft_updated_at');
        });

        // The original three-field format is kept for history but is no longer required.
        Schema::table('lessons', function (Blueprint $table) {
            $table->text('intuition')->nullable()->change();
            $table->text('key_points')->nullable()->change();
            $table->text('interview_angle')->nullable()->change();
        });

        Schema::create('lesson_revisions', function (Blueprint $table) {
            $table->id();
            $table->foreignId('lesson_id')->constrained()->cascadeOnDelete();
            $table->foreignId('user_id')->nullable()->constrained()->nullOnDelete();
            $table->string('title');
            $table->unsignedSmallInteger('minutes');
            $table->json('blocks');
            $table->timestamp('created_at')->nullable();
        });

        // Convert every existing lesson into blocks so learners see the same text as before.
        DB::table('lessons')->orderBy('id')->each(function ($lesson) {
            DB::table('lessons')->where('id', $lesson->id)->update([
                'blocks' => json_encode(LessonBlocks::fromLegacy(
                    (string) $lesson->intuition,
                    json_decode((string) $lesson->key_points, true) ?: [],
                    (string) $lesson->interview_angle,
                )),
                'published_at' => $lesson->updated_at ?? now(),
            ]);
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('lesson_revisions');
        Schema::table('lessons', function (Blueprint $table) {
            $table->dropColumn(['blocks', 'draft', 'draft_updated_at', 'published_at']);
        });
    }
};
