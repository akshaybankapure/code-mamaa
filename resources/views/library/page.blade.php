@extends('library.layout')
@section('content')
<div class="page-grid">
  <article class="article">
    <p class="eyebrow">{{ $section['singular'] }}@if ($trackLabel) · {{ $trackLabel }}@endif</p>
    <h1>{{ $page->title }}</h1>
    @if ($page->updated)<p class="muted small">Updated <time datetime="{{ $page->updated }}">{{ \Illuminate\Support\Carbon::parse($page->updated)->format('j M Y') }}</time></p>@endif
    <div class="prose">{!! $html !!}</div>
    <div class="read-mark" data-page="{{ $page->section }}/{{ $page->slug }}" hidden></div>
    @include('library.cta')
    <nav class="pager" aria-label="More in {{ $section['label'] }}">
      @if ($prev)<a href="{{ $libraryUrl }}{{ $prev->section }}/{{ $prev->slug }}/"><span>Previous</span>{{ $prev->title }}</a>@else<span></span>@endif
      @if ($next)<a class="next" href="{{ $libraryUrl }}{{ $next->section }}/{{ $next->slug }}/"><span>Next</span>{{ $next->title }}</a>@endif
    </nav>
  </article>
  <aside class="side">
    @if (count($toc) > 2)
    <div class="box toc">
      <h2>On this page</h2>
      <ol>@foreach ($toc as $t)<li><a href="#{{ $t['id'] }}">{{ $t['text'] }}</a></li>@endforeach</ol>
    </div>
    @endif
    @if ($related->isNotEmpty())
    <div class="box">
      <h2>Related</h2>
      <ul>@foreach ($related as $r)<li><a href="{{ $libraryUrl }}{{ $r->section }}/{{ $r->slug }}/">{{ $r->title }}</a></li>@endforeach</ul>
    </div>
    @endif
    @if ($practice)
    <div class="box side-cta">
      <p><strong>Practise this pattern</strong> on hand-picked problems in a full code editor.</p>
      <a class="btn" href="{{ $practice }}">Practise {{ strtolower($page->title) }}</a>
    </div>
    @endif
    <div class="box side-cta">
      <p><strong>Interviewing soon?</strong> Find out which of these topics you actually need to study.</p>
      <a class="btn" href="{{ $home }}{{ $cta['path'] }}?from=library-side">Free skill assessment</a>
    </div>
  </aside>
</div>
@endsection
