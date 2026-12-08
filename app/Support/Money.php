<?php

namespace App\Support;

final class Money
{
    private const SYMBOLS = ['INR' => '₹', 'USD' => '$', 'EUR' => '€', 'GBP' => '£'];

    public static function format(int $minor, string $currency): string
    {
        $symbol = self::SYMBOLS[strtoupper($currency)] ?? strtoupper($currency).' ';
        $major = $minor / 100;

        return $symbol.number_format($major, fmod($major, 1.0) === 0.0 ? 0 : 2);
    }
}
