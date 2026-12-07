<?php

use App\Http\Controllers\AssessmentController;
use App\Http\Controllers\DashboardController;
use App\Http\Controllers\LessonController;
use App\Http\Controllers\MockInterviewController;
use App\Http\Controllers\OnboardingController;
use App\Http\Controllers\PlanController;
use App\Http\Controllers\PracticeController;
use App\Http\Controllers\ProfileController;
use App\Http\Middleware\EnsureOnboarded;
use Illuminate\Support\Facades\Route;
use Inertia\Inertia;

Route::get('/', function () {
    return Inertia::render('Welcome', [
        'canLogin' => Route::has('login'),
        'canRegister' => Route::has('register'),
        'roles' => array_values(config('learning.roles')),
    ]);
})->name('home');

Route::middleware('auth')->group(function () {
    Route::get('/onboarding', [OnboardingController::class, 'show'])->name('onboarding.show');
    Route::post('/onboarding', [OnboardingController::class, 'store'])->name('onboarding.store');

    Route::get('/profile', [ProfileController::class, 'edit'])->name('profile.edit');
    Route::patch('/profile', [ProfileController::class, 'update'])->name('profile.update');
    Route::delete('/profile', [ProfileController::class, 'destroy'])->name('profile.destroy');
});

Route::middleware(['auth', 'verified', EnsureOnboarded::class])->group(function () {
    Route::get('/dashboard', DashboardController::class)->name('dashboard');

    Route::post('/assessment', [AssessmentController::class, 'start'])->name('assessment.start');
    Route::get('/assessment/{assessment}', [AssessmentController::class, 'show'])->name('assessment.show');
    Route::post('/assessment/{assessment}/answer', [AssessmentController::class, 'answer'])->name('assessment.answer');
    Route::post('/assessment/{assessment}/finish', [AssessmentController::class, 'finish'])->name('assessment.finish');
    Route::get('/assessment/{assessment}/result', [AssessmentController::class, 'result'])->name('assessment.result');

    Route::get('/plan', PlanController::class)->name('plan');

    Route::get('/learn/{skill:slug}', [LessonController::class, 'show'])->name('lessons.show');

    Route::get('/practice/{skill:slug}', [PracticeController::class, 'show'])->name('practice.show');
    Route::post('/practice', [PracticeController::class, 'store'])->middleware('throttle:30,1')->name('practice.store');

    Route::get('/mocks', [MockInterviewController::class, 'index'])->name('mocks.index');
    Route::post('/mocks', [MockInterviewController::class, 'store'])->middleware('throttle:10,1')->name('mocks.store');
    Route::get('/mocks/{mock}', [MockInterviewController::class, 'show'])->name('mocks.show');
    Route::post('/mocks/{mock}/reply', [MockInterviewController::class, 'reply'])->middleware('throttle:30,1')->name('mocks.reply');
    Route::post('/mocks/{mock}/finish', [MockInterviewController::class, 'finish'])->name('mocks.finish');
});

require __DIR__.'/auth.php';
