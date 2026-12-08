<?php

namespace App\Models;

use App\Services\Library\Page;
use Illuminate\Database\Eloquent\Model;

class LibraryPage extends Model
{
    protected $guarded = [];

    protected function casts(): array
    {
        return ['published_at' => 'datetime'];
    }

    public function toPage(): Page
    {
        return new Page(
            section: $this->section,
            slug: $this->slug,
            title: $this->title,
            description: $this->description,
            body: $this->body,
            track: $this->track,
            related: array_values(array_filter(array_map('trim', explode(',', (string) $this->related)))),
            updated: ($this->updated_at ?? now())->toDateString(),
            review: 'passed',
            origin: 'admin',
        );
    }
}
