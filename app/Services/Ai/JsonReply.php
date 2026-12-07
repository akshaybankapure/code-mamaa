<?php

namespace App\Services\Ai;

/** Pulls the first JSON object out of a model reply (models sometimes wrap JSON in prose or fences). */
class JsonReply
{
    public static function parse(string $text): ?array
    {
        $start = strpos($text, '{');
        $end = strrpos($text, '}');
        if ($start === false || $end === false || $end < $start) {
            return null;
        }
        $decoded = json_decode(substr($text, $start, $end - $start + 1), true);

        return is_array($decoded) ? $decoded : null;
    }
}
