@extends('library.layout')
@section('content')
<header class="intro">
  <h1>{{ $info['label'] }}</h1>
  <p class="lead">{{ $info['intro'] }}</p>
  <p class="muted small">{{ $count }} {{ \Illuminate\Support\Str::plural('page', $count) }}, free to read.</p>
</header>
@forelse ($groups as $track => $pages)
<section class="group">
  <h2>{{ config('library.tracks')[$track] ?? 'More' }}</h2>
  <ul class="cards">
    @foreach ($pages as $p)
    <li data-key="{{ $p->section }}/{{ $p->slug }}"><a href="{{ $libraryUrl }}{{ $p->section }}/{{ $p->slug }}/"><strong>{{ $p->title }}</strong><span>{{ $p->description }}</span></a></li>
    @endforeach
  </ul>
</section>
@empty
<p class="muted">Pages are on their way.</p>
@endforelse
@include('library.cta')
@endsection
