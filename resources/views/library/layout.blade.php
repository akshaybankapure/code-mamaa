<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ $meta['title'] }}</title>
<meta name="description" content="{{ $meta['description'] }}">
<link rel="canonical" href="{{ $meta['canonical'] }}">
@unless ($meta['index'])
<meta name="robots" content="noindex, follow">
@endunless
<meta property="og:type" content="{{ $meta['type'] }}">
<meta property="og:site_name" content="{{ $brand }}">
<meta property="og:title" content="{{ $meta['title'] }}">
<meta property="og:description" content="{{ $meta['description'] }}">
<meta property="og:url" content="{{ $meta['canonical'] }}">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="{{ $meta['title'] }}">
<meta name="twitter:description" content="{{ $meta['description'] }}">
<link rel="icon" href="/favicon.ico">
<link rel="stylesheet" href="{{ $css }}">
<script src="{{ $js }}" defer></script>
<script>try{var t=localStorage.getItem('theme');if(t==='dark'||((!t||t==='system')&&matchMedia('(prefers-color-scheme: dark)').matches))document.documentElement.classList.add('dark')}catch(e){}</script>
@foreach ($meta['jsonLd'] as $ld)
<script type="application/ld+json">{!! $ld !!}</script>
@endforeach
</head>
<body>
<header class="site-header">
  <div class="wrap bar">
    <a class="brand" href="{{ $home }}/">{{ $brand }}</a>
    <nav class="top-nav" aria-label="Library sections">
      <a href="{{ $libraryUrl }}">Library</a>
      @foreach ($navSections as $s)
      <a href="{{ $s['url'] }}">{{ $s['label'] }}</a>
      @endforeach
    </nav>
    <div class="auth" data-auth>
      <a href="{{ $home }}/login">Log in</a>
      <a class="btn" href="{{ $home }}{{ $cta['path'] }}">Start free</a>
    </div>
  </div>
</header>
<main class="wrap">
  <nav class="crumbs" aria-label="Breadcrumb">
    @foreach ($crumbs as $c)
      @if ($loop->last)<span aria-current="page">{{ $c['name'] }}</span>@else<a href="{{ $c['url'] }}">{{ $c['name'] }}</a><span class="sep">/</span>@endif
    @endforeach
  </nav>
  @yield('content')
</main>
<footer class="site-footer">
  <div class="wrap">
    <p><strong>{{ $brand }}</strong> gets experienced engineers interview-ready for ML engineer, AI engineer and data scientist roles.</p>
    <p class="links">
      <a href="{{ $libraryUrl }}">Free library</a>
      @foreach ($navSections as $s)<a href="{{ $s['url'] }}">{{ $s['label'] }}</a>@endforeach
      <a href="{{ $home }}{{ $cta['path'] }}">Create a free account</a>
    </p>
    <p class="muted">&copy; {{ $year }} {{ $brand }}. Everything in this library is free to read, no sign-up needed.</p>
  </div>
</footer>
</body>
</html>
