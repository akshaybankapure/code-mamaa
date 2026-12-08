<?php

namespace App\Services\Library;

use RuntimeException;

/** The AI provider's quota is used up for now; stop the run and leave the remaining topics queued. */
class QuotaExhausted extends RuntimeException {}
