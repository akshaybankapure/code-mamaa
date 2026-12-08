<?php

namespace App\Services\Content;

/** Turns a YouTube, Vimeo or Loom link into a privacy-friendly embed URL. */
class VideoEmbed
{
    public static function parse(string $url): ?string
    {
        $parts = parse_url(trim($url));
        if (! $parts || ($parts['scheme'] ?? '') !== 'https' || empty($parts['host'])) {
            return null;
        }
        $host = strtolower(preg_replace('/^(www\.|m\.)/', '', $parts['host']));
        $path = $parts['path'] ?? '';
        parse_str($parts['query'] ?? '', $query);

        $youtube = match (true) {
            $host === 'youtu.be' => trim($path, '/'),
            in_array($host, ['youtube.com', 'youtube-nocookie.com'], true) && $path === '/watch' => $query['v'] ?? '',
            in_array($host, ['youtube.com', 'youtube-nocookie.com'], true) && preg_match('#^/(embed|shorts|live)/([^/]+)#', $path, $m) === 1 => $m[2],
            default => null,
        };
        if ($youtube !== null) {
            return preg_match('/^[A-Za-z0-9_-]{6,20}$/', $youtube) ? "https://www.youtube-nocookie.com/embed/{$youtube}" : null;
        }

        if (in_array($host, ['vimeo.com', 'player.vimeo.com'], true) && preg_match('#/(\d{5,12})(?:$|/)#', $path, $m)) {
            return "https://player.vimeo.com/video/{$m[1]}";
        }

        if ($host === 'loom.com' && preg_match('#^/(share|embed)/([a-f0-9]{16,40})#', $path, $m)) {
            return "https://www.loom.com/embed/{$m[2]}";
        }

        return null;
    }
}
