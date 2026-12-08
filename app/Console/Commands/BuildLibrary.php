<?php

namespace App\Console\Commands;

use App\Services\Library\Builder;
use Illuminate\Console\Command;

class BuildLibrary extends Command
{
    protected $signature = 'library:build';

    protected $description = 'Render the free library (repo markdown + published admin pages) to static HTML and write sitemap.xml';

    public function handle(Builder $builder): int
    {
        $started = microtime(true);
        $stats = $builder->buildAll();
        $this->info(sprintf(
            'Built %d library pages in %d sections (%d flagged, kept out of search) to %s in %.1fs.',
            $stats['pages'], $stats['sections'], $stats['flagged'], $builder->outputPath(), microtime(true) - $started,
        ));

        return self::SUCCESS;
    }
}
