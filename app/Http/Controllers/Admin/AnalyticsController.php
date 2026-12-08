<?php

namespace App\Http\Controllers\Admin;

use App\Http\Controllers\Controller;
use App\Services\Analytics\AdminAnalytics;
use Illuminate\Http\Request;
use Inertia\Inertia;
use Inertia\Response;

class AnalyticsController extends Controller
{
    public function __invoke(Request $request, AdminAnalytics $analytics): Response
    {
        return Inertia::render('Admin/Dashboard', [
            'stats' => $analytics->summary($request->boolean('refresh')),
        ]);
    }
}
