# Code Mamaa

A web app that gets experienced engineers interview-ready for **ML Engineer**, **AI / LLM Engineer** and **Data Scientist** roles. Instead of a long course, it runs a tight loop:

1. **Onboard**: target role, level, interview date and weekly study hours.
2. **Skill assessment**: adaptive multiple-choice diagnostic across 8 tracks (each skill starts at medium difficulty and steps up or down).
3. **Weekly plan**: gaps ranked by *interview weight × weakness*, packed into the weeks before the interview. Recalculated live after every session.
4. **Learn and practise**: 10-minute lessons ending in an "explain it back" check, plus graded practice questions.
5. **Mock interviews**: text interviews by round type, targeting the learner's weakest skills, with a follow-up per question and a rubric scorecard.
6. **Readiness score**: 70% weighted skill mastery + 30% recent mock scores; 75 means "start applying".

## Stack

- Laravel 13 (PHP 8.3+), MySQL / MariaDB
- React 18 with Inertia.js, Tailwind CSS, built with Vite
- Auth from Laravel Breeze (register, login, email verification, password reset)

Chosen for shared hosting: plain PHP + MySQL, no long-running Node process, no queue worker required.

## AI provider

AI features (grading free-text answers and phrasing the mock interviewer) call any **OpenAI-compatible chat completions API**, configured in `.env`:

```
AI_BASE_URL=https://your-provider.example/v1
AI_API_KEY=...
AI_MODEL=...
```

With no key set, the app still works end to end: answers are graded offline by rubric keyword coverage and the interviewer uses scripted turns. If the provider errors, the app falls back to the offline path automatically.

## Local setup

```bash
composer install
npm install
cp .env.example .env
php artisan key:generate
# set DB_* in .env, then:
php artisan migrate --seed      # content + a local demo user (test@example.com / password)
npm run build                   # or `npm run dev` while developing
php artisan serve
```

## Tests

```bash
php artisan test                                      # SQLite in memory
vendor/bin/phpunit -c phpunit.mysql.xml                # against a MySQL "testing" database
```

## Deploying to shared hosting (e.g. Hostinger)

1. Build assets locally or in CI: `npm ci && npm run build` (produces `public/build`).
2. Upload the project, run `composer install --no-dev --optimize-autoloader`.
3. Point the domain's document root at `public/` (or a subdomain folder whose `index.php` points to it).
4. Set `.env`: `APP_ENV=production`, `APP_DEBUG=false`, `APP_URL`, `DB_*`, `MAIL_*`, `AI_*`.
5. `php artisan migrate --force && php artisan db:seed --class=ContentSeeder --force`
6. `php artisan config:cache && php artisan route:cache && php artisan view:cache`

Sessions, cache and queue use the database driver, so no Redis is needed.

## Content

Starter curriculum lives in `database/seeders/content/*.php`: 8 tracks, 24 skills, each with a lesson, three multiple-choice questions (easy, medium, hard) and one "explain it" question with a rubric. Role weights per track are in `config/learning.php`. Re-running `ContentSeeder` updates content in place and keeps learner history.

## Not built yet

- Payments and free trial
- Content admin screens (content is edited in the seed files for now)
- In-browser code execution labs, voice mock interviews, resume / job description upload
- Spaced-repetition cards
