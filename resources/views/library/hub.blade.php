@extends('library.layout')
@section('content')
<header class="intro">
  <h1>Free AI and ML interview prep library</h1>
  <p class="lead">Concepts, interview questions with model answers, coding patterns, cheat sheets, comparisons and a glossary for ML engineer, AI engineer and data scientist interviews. Free to read, no sign-up.</p>
</header>
@foreach ($sectionsList as $s)
<section class="group">
  <div class="group-head">
    <h2><a href="{{ $libraryUrl }}{{ $s['key'] }}/">{{ $s['label'] }}</a></h2>
    <a class="muted small" href="{{ $libraryUrl }}{{ $s['key'] }}/">All {{ $s['count'] }} &rarr;</a>
  </div>
  <p class="muted">{{ $s['intro'] }}</p>
  @if ($s['pages']->isNotEmpty())
  <ul class="cards">
    @foreach ($s['pages'] as $p)
    <li data-key="{{ $p->section }}/{{ $p->slug }}"><a href="{{ $libraryUrl }}{{ $p->section }}/{{ $p->slug }}/"><strong>{{ $p->title }}</strong><span>{{ $p->description }}</span></a></li>
    @endforeach
  </ul>
  @endif
</section>
@endforeach
@include('library.cta')
@endsection
