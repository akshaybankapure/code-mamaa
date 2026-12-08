<?php

namespace App\Services\Ai;

/** Removes <think>…</think> reasoning that reasoning models can emit before the answer. */
class ReasoningFilter
{
    public static function strip(string $text): string
    {
        // Complete reasoning blocks.
        $text = preg_replace('/<think>.*?<\/think>/is', '', $text) ?? $text;

        // A closing tag with no opening tag: everything before it was reasoning.
        if (($pos = stripos($text, '</think>')) !== false) {
            $text = substr($text, $pos + strlen('</think>'));
        }

        // An opening tag that never closed (reply cut off mid-thought): drop the rest.
        if (($pos = stripos($text, '<think>')) !== false) {
            $text = substr($text, 0, $pos);
        }

        return trim($text);
    }
}
