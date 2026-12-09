<?php

use App\Http\Controllers\Admin;
use App\Http\Controllers\AssessmentController;
use App\Http\Controllers\BillingController;
use App\Http\Controllers\DashboardController;
use App\Http\Controllers\DsaController;
use App\Http\Controllers\LessonController;
use App\Http\Controllers\LibraryProgressController;
use App\Http\Controllers\MockInterviewController;
use App\Http\Controllers\OnboardingController;
use App\Http\Controllers\PlanController;
use App\Http\Controllers\PracticeController;
use App\Http\Controllers\ProfileController;
use App\Http\Controllers\RoadmapController;
use App\Http\Controllers\TutorController;
use App\Http\Controllers\WebhookController;
use App\Http\Controllers\WelcomeController;
use App\Http\Middleware\EnsureOnboarded;
use Illuminate\Support\Facades\Route;

Route::get('/', WelcomeController::class)->name('home');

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

    // The free library is open to every signed-in learner, paid or not.
    Route::get('/my-library', [LibraryProgressController::class, 'index'])->name('library.progress');
    Route::get('/my-library/reads', [LibraryProgressController::class, 'reads'])->middleware('throttle:120,1')->name('library.reads');
    Route::post('/my-library/reads', [LibraryProgressController::class, 'store'])->middleware('throttle:60,1')->name('library.reads.store');
});

Route::get('/content-assets/{name}', [Admin\Content\LessonStudioController::class, 'asset'])->name('content.asset');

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

        Route::get('/content', Admin\Content\OverviewController::class)->name('content.index');
        Route::post('/content/tracks', [Admin\Content\TrackController::class, 'store'])->name('content.tracks.store');
        Route::patch('/content/tracks/{track}', [Admin\Content\TrackController::class, 'update'])->name('content.tracks.update');
        Route::post('/content/tracks/{track}/move', [Admin\Content\TrackController::class, 'move'])->name('content.tracks.move');
        Route::delete('/content/tracks/{track}', [Admin\Content\TrackController::class, 'destroy'])->name('content.tracks.destroy');
        Route::post('/content/skills', [Admin\Content\SkillController::class, 'store'])->name('content.skills.store');
        Route::get('/content/skills/{skill}', [Admin\Content\SkillController::class, 'show'])->name('content.skills.show');
        Route::patch('/content/skills/{skill}', [Admin\Content\SkillController::class, 'update'])->name('content.skills.update');
        Route::post('/content/skills/{skill}/move', [Admin\Content\SkillController::class, 'move'])->name('content.skills.move');
        Route::delete('/content/skills/{skill}', [Admin\Content\SkillController::class, 'destroy'])->name('content.skills.destroy');
        Route::post('/content/skills/{skill}/questions', [Admin\Content\QuestionController::class, 'store'])->name('content.questions.store');
        Route::patch('/content/questions/{question}', [Admin\Content\QuestionController::class, 'update'])->name('content.questions.update');
        Route::delete('/content/questions/{question}', [Admin\Content\QuestionController::class, 'destroy'])->name('content.questions.destroy');
        Route::get('/content/lessons/{lesson}', [Admin\Content\LessonStudioController::class, 'edit'])->name('content.lessons.edit');
        Route::put('/content/lessons/{lesson}/draft', [Admin\Content\LessonStudioController::class, 'saveDraft'])->middleware('throttle:120,1')->name('content.lessons.draft');
        Route::post('/content/lessons/{lesson}/publish', [Admin\Content\LessonStudioController::class, 'publish'])->name('content.lessons.publish');
        Route::delete('/content/lessons/{lesson}/draft', [Admin\Content\LessonStudioController::class, 'discard'])->name('content.lessons.discard');
        Route::post('/content/lessons/{lesson}/revisions/{revision}/restore', [Admin\Content\LessonStudioController::class, 'restore'])->name('content.lessons.restore');
        Route::post('/content/lessons/{lesson}/ai-draft', [Admin\Content\AiDraftController::class, 'lesson'])->middleware('throttle:10,1')->name('content.lessons.ai-draft');
        Route::post('/content/lessons/{lesson}/ai-review', [Admin\Content\AiDraftController::class, 'review'])->middleware('throttle:10,1')->name('content.lessons.ai-review');
        Route::post('/content/skills/{skill}/ai-questions', [Admin\Content\AiDraftController::class, 'questions'])->middleware('throttle:10,1')->name('content.skills.ai-questions');
        Route::post('/content/uploads', [Admin\Content\LessonStudioController::class, 'upload'])->middleware('throttle:30,1')->name('content.uploads');

        Route::get('/library', [Admin\LibraryController::class, 'index'])->name('library.index');
        Route::get('/library/create', [Admin\LibraryController::class, 'create'])->name('library.create');
        Route::post('/library', [Admin\LibraryController::class, 'store'])->name('library.store');
        Route::post('/library/preview', [Admin\LibraryController::class, 'preview'])->middleware('throttle:120,1')->name('library.preview');
        Route::post('/library/rebuild', [Admin\LibraryController::class, 'rebuild'])->middleware('throttle:6,1')->name('library.rebuild');
        Route::get('/library/{libraryPage}/edit', [Admin\LibraryController::class, 'edit'])->name('library.edit');
        Route::put('/library/{libraryPage}', [Admin\LibraryController::class, 'update'])->name('library.update');
        Route::post('/library/{libraryPage}/publish', [Admin\LibraryController::class, 'publish'])->name('library.publish');
        Route::post('/library/{libraryPage}/unpublish', [Admin\LibraryController::class, 'unpublish'])->name('library.unpublish');
        Route::delete('/library/{libraryPage}', [Admin\LibraryController::class, 'destroy'])->name('library.destroy');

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
    Route::get('/roadmap', RoadmapController::class)->name('roadmap');

    Route::post('/tutor/lessons/{skill:slug}', [TutorController::class, 'lesson'])->middleware('throttle:12,1')->name('tutor.lesson');
    Route::post('/tutor/dsa/{problem}', [TutorController::class, 'problem'])->middleware('throttle:12,1')->name('tutor.dsa');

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
