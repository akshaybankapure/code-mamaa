<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    /**
     * Pages admins add to the free library. One compact row per page (markdown, a few KB);
     * visitors never read this table, because publishing writes the page out as static HTML.
     */
    public function up(): void
    {
        Schema::create('library_pages', function (Blueprint $table) {
            $table->id();
            $table->string('section', 40);
            $table->string('slug', 120);
            $table->string('title', 160);
            $table->string('description', 300);
            $table->string('track', 40)->nullable();
            $table->string('related', 500)->nullable();
            $table->mediumText('body');
            $table->timestamp('published_at')->nullable();
            $table->foreignId('updated_by')->nullable()->constrained('users')->nullOnDelete();
            $table->timestamps();
            $table->unique(['section', 'slug']);
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('library_pages');
    }
};
