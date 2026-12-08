<?php

use App\Http\Controllers\Admin;
use App\Http\Controllers\AssessmentController;
use App\Http\Controllers\BillingController;
use App\Http\Controllers\DashboardController;
use App\Http\Controllers\DsaController;
use App\Http\Controllers\LessonController;
use App\Http\Controllers\MockInterviewController;
use App\Http\Controllers\OnboardingController;
use App\Http\Controllers\PlanController;
use App\Http\Controllers\PracticeController;
use App\Http\Controllers\ProfileController;
use App\Http\Controllers\WebhookController;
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

Route::middleware(['auth', 'verified'])->group(function () {
    Route::get('/billing', [BillingController::class, 'index'])->name('billing.index');
    Route::post('/billing/checkout', [BillingController::class, 'checkout'])->middleware('throttle:10,1')->name('billing.checkout');
    Route::get('/billing/return/{payment}', [BillingController::class, 'return'])->name('billing.return');
    Route::post('/billing/confirm/{payment}', [BillingController::class, 'confirm'])->middleware('throttle:20,1')->name('billing.confirm');
});

Route::post('/webhooks/{gateway}', WebhookController::class)
    ->whereIn('gateway', ['razorpay', 'stripe'])
    ->middleware('throttle:120,1')
    ->name('webhooks');

Route::middleware(['auth', 'verified', 'staff'])->prefix('admin')->name('admin.')->group(function () {
    Route::get('/', Admin\AnalyticsController::class)->name('dashboard');

    Route::get('/users', [Admin\UserController::class, 'index'])->name('users.index');
    Route::get('/users/{user}', [Admin\UserController::class, 'show'])->name('users.show');
    Route::post('/users/{user}/suspend', [Admin\UserController::class, 'suspend'])->name('users.suspend');
    Route::post('/users/{user}/unsuspend', [Admin\UserController::class, 'unsuspend'])->name('users.unsuspend');

    Route::get('/payments', [Admin\PaymentController::class, 'index'])->name('payments.index');

    Route::get('/security', [Admin\SecurityController::class, 'index'])->name('security.index');
    Route::post('/security/events/{event}/review', [Admin\SecurityController::class, 'review'])->name('security.review');
    Route::post('/security/blocks', [Admin\SecurityController::class, 'block'])->name('security.block');
    Route::delete('/security/blocks/{block}', [Admin\SecurityController::class, 'unblock'])->name('security.unblock');

    Route::get('/audit', Admin\AuditController::class)->name('audit');

    // Full admins only.
    Route::middleware('staff:admin')->group(function () {
        Route::patch('/users/{user}/role', [Admin\UserController::class, 'role'])->name('users.role');
        Route::post('/users/{user}/grant', [Admin\UserController::class, 'grant'])->name('users.grant');

        Route::get('/plans', [Admin\PlanController::class, 'index'])->name('plans.index');
        Route::post('/plans', [Admin\PlanController::class, 'store'])->name('plans.store');
        Route::patch('/plans/{plan}', [Admin\PlanController::class, 'update'])->name('plans.update');

        Route::get('/content', [Admin\ContentController::class, 'index'])->name('content.index');
        Route::get('/content/lessons/{lesson}', [Admin\ContentController::class, 'edit'])->name('content.edit');
        Route::patch('/content/lessons/{lesson}', [Admin\ContentController::class, 'update'])->name('content.update');

        Route::get('/dsa', [Admin\DsaProblemController::class, 'index'])->name('dsa.index');
        Route::get('/dsa/create', [Admin\DsaProblemController::class, 'create'])->name('dsa.create');
        Route::post('/dsa', [Admin\DsaProblemController::class, 'store'])->name('dsa.store');
        Route::get('/dsa/{problem}/edit', [Admin\DsaProblemController::class, 'edit'])->name('dsa.edit');
        Route::put('/dsa/{problem}', [Admin\DsaProblemController::class, 'update'])->name('dsa.update');
    });
});

Route::middleware(['auth', 'verified', EnsureOnboarded::class, 'access'])->group(function () {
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

    Route::get('/dsa', [DsaController::class, 'index'])->name('dsa.index');
    Route::get('/dsa/{problem}', [DsaController::class, 'show'])->name('dsa.show');
    Route::get('/dsa/{problem}/tests', [DsaController::class, 'tests'])->middleware('throttle:60,1')->name('dsa.tests');
    Route::post('/dsa/{problem}/submissions', [DsaController::class, 'submit'])->middleware('throttle:30,1')->name('dsa.submit');

    Route::get('/mocks', [MockInterviewController::class, 'index'])->name('mocks.index');
    Route::post('/mocks', [MockInterviewController::class, 'store'])->middleware('throttle:10,1')->name('mocks.store');
    Route::get('/mocks/{mock}', [MockInterviewController::class, 'show'])->name('mocks.show');
    Route::post('/mocks/{mock}/reply', [MockInterviewController::class, 'reply'])->middleware('throttle:30,1')->name('mocks.reply');
    Route::post('/mocks/{mock}/finish', [MockInterviewController::class, 'finish'])->name('mocks.finish');
});

require __DIR__.'/auth.php';
