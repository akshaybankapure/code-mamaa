# Code Mamaa

A web app that gets experienced engineers interview-ready for **ML Engineer**, **AI / LLM Engineer** and **Data Scientist** roles. Instead of a long course, it runs a tight loop:

1. **Onboard**: target role, level, interview date and weekly study hours.
2. **Skill assessment**: adaptive multiple-choice diagnostic across 8 tracks (each skill starts at medium difficulty and steps up or down).
3. **Weekly plan**: gaps ranked by *interview weight × weakness*, packed into the weeks before the interview. Recalculated live after every session.
4. **Learn and practise**: 10-minute lessons ending in an "explain it back" check, plus graded practice questions.
5. **Mock interviews**: text interviews by round type, targeting the learner's weakest skills, with a follow-up per question and a rubric scorecard.
6. **Readiness score**: 70% weighted skill mastery + 30% recent mock scores; 75 means "start applying".

## Content studio

Admins write lessons under **Admin > Content** in a block editor with a live side-by-side preview. Blocks: section headings, Markdown text (tables, links, inline `$maths$`), callouts (tip, key idea, common mistake, "in the interview"), highlighted code, LaTeX formulas, images (uploaded to `storage/app/private/content-assets`, served at `/content-assets/...`), YouTube/Vimeo/Loom embeds, worked examples with a hidden solution, and inline quick-check quizzes.

Edits autosave as a draft that learners don't see; **Publish** makes them live and keeps a version you can roll back to. The studio also creates and reorders tracks and skills, sets each skill's interview weight per role, and manages the multiple-choice and explain-it-back question banks. Skills or questions that learners have answered can't be deleted, so their history stays intact.

## Coding practice (DSA)

A problem bank with an IDE-style editor (CodeMirror: highlighting, autocomplete, bracket matching, multiple cursors, resizable panes, a console and custom test cases). Learners write solutions in JavaScript, Python, C++ or Java, **run** them against the examples, then **submit** against every test, including hidden ones. Progress, submission history and an editorial that unlocks after solving are tracked per learner; admins manage problems under **Admin > DSA problems**.

Code runs entirely in the learner's browser with [`@neuralinc1/code-runner`](https://www.npmjs.com/package/@neuralinc1/code-runner) (Web Workers + WebAssembly), so the server only serves problems and stores verdicts. This keeps shared hosting load near zero.

- `npm install`, `npm run dev` and `npm run build` all copy the runner's worker files to `public/runner/` (deploy that folder with `public/build`). Without them every run fails with "worker crashed"; the editor now says so and points here.
- Python and C++ runtimes load from jsDelivr on first use and are cached by the browser. To self-host them instead, see `DSA_PYODIDE_URL` / `DSA_CLANG_URL` in `config/dsa.php`.
- Java: `npm run build` also downloads TeaVM's in-browser Java compiler (~7.5 MB) to `public/runner/teavm/` from teavm.org (skipped when already there). Learners only download it the first time they run Java. If the download fails, the build carries on and Java is hidden until those files exist.
- Seed or top up the starter bank of 20 problems with `php artisan db:seed --class=DsaSeeder --force`. It only adds missing problems, so admin edits are kept.
- Verdicts are computed in the browser, so a determined learner could fake their own results. That only affects their own progress; re-check on a server before using results for anything public such as leaderboards or certificates.

## Stack

- Laravel 13 (PHP 8.3+), MySQL / MariaDB
- React 18 with Inertia.js, Tailwind CSS, built with Vite
- Auth from Laravel Breeze (register, login, email verification, password reset)

Chosen for shared hosting: plain PHP + MySQL, no long-running Node process, no queue worker required.

## AI provider

AI features (grading free-text answers and phrasing the mock interviewer) call any **OpenAI-compatible chat completions API**, configured in `.env`. For example, Groq:

```
AI_BASE_URL=https://api.groq.com/openai/v1
AI_API_KEY=...                       # never commit it
AI_MODEL=qwen/qwen3.8-27b
AI_TEMPERATURE=0.6
AI_MAX_COMPLETION_TOKENS=2048
AI_TOP_P=0.95
AI_REASONING_EFFORT=default          # leave empty for models without reasoning controls
AI_STREAM=true
```

The **AI tutor** (a drawer on every lesson and a tab on every coding problem) answers questions grounded in that page's content: explain simpler, worked example, quiz me, how interviewers ask it, explain a selected passage; and for problems a hint, a code review, why a run failed, or complexity. On unsolved problems it is told never to give the full solution. It is capped by `AI_TUTOR_MAX_TOKENS` (default 1200 per reply), sends at most the last 6 messages of history, and allows `AI_TUTOR_DAILY_LIMIT` questions per learner per day (default 15). Without a key it falls back to answers built from the lesson or the problem's hints.

**Free-tier rate limits.** When the provider answers 429, the app stops calling it for the `Retry-After` time (or `AI_COOLDOWN_SECONDS`, default 30) and every live feature falls back on its own: the tutor says it is busy and answers from the material, grading uses the offline keyword grader, and mock interviews use scripted turns.

**AI content drafting** (admin only). In the lesson studio, *Draft with AI* writes a full lesson for the skill (intuition, mechanics, a worked example, common mistakes, the interview angle, quick checks), then a second strict pass reviews it and lists anything to fix. The result is only a draft: nothing reaches learners until an admin publishes it. On a skill's page, *Suggest questions* drafts multiple-choice questions that are added one at a time with *Add*. Admins get `AI_CONTENT_DAILY_LIMIT` calls a day (default 30); `AI_CONTENT_MAX_TOKENS` (default 4000) caps a lesson.

To fill thin lessons in bulk, run `php artisan content:draft-lessons` (or `--skill=slug` for specific ones, `--dry-run` to preview). Each lesson is drafted, reviewed, revised once if needed, and saved as a draft marked *AI draft* in Admin > Content, with any remaining reviewer notes attached. It pauses between lessons (`--pause`, default 20 s), waits out rate limits, never overwrites a draft in progress, and can simply be re-run to carry on after an interruption.

`--publish-clean` publishes the drafts that the final review passes with no notes (and that are longer than the live lesson); flagged ones stay as drafts. `--model` runs it on another model (a comma-separated list picks the first one the provider offers) so the live tutor keeps its own quota, `--max-tokens` caps each draft, and `--max-minutes` bounds a run. When the day's quota is spent it stops with exit code 3. The **Fill out lessons** workflow (Actions) runs all of this on the server over SSH every two hours until no lesson is thin.

Replies are streamed, and any `<think>…</think>` reasoning the model emits is removed before the text is used.

With no key set, the app still works end to end: answers are graded offline by rubric keyword coverage and the interviewer uses scripted turns. If the provider errors, the app falls back to the offline path automatically.

## Local setup

```bash
composer install
npm install
cp .env.example .env
php artisan key:generate
# set DB_* in .env, then:
php artisan migrate --seed      # content, plans, demo learner test@example.com and admin admin@example.com (password: password)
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
4. Set `.env`: `APP_ENV=production`, `APP_DEBUG=false`, `APP_URL`, `DB_*`, `MAIL_*`, `AI_*`, and `DSA_LANGUAGES=javascript,python,cpp,java` (or leave it unset for all four).
5. `php artisan migrate --force && php artisan db:seed --class=ContentSeeder --force && php artisan db:seed --class=PlanSeeder --force && php artisan db:seed --class=DsaSeeder --force`
6. `php artisan config:cache && php artisan route:cache && php artisan view:cache`
7. Register your own account in the app, then `php artisan app:make-admin you@yourdomain.com`.
8. Optional cron (hPanel > Cron Jobs): `* * * * * php /path/to/artisan schedule:run` prunes old login events daily.

Sessions, cache and queue use the database driver, so no Redis is needed.

### Automated deploy to Hostinger (GitHub Actions)

`.github/workflows/deploy.yml` builds the app and uploads it over SSH. It runs on every push to `main` (so every merged PR deploys) and can also be started by hand (Actions > Deploy > Run workflow). Until the `DEPLOY_*` secrets are set, runs are skipped. Hostinger's own Git deploy is not used because it can't run Composer, the Vite build or migrations for a Laravel app.

One-time setup:

1. In hPanel: set the website to PHP 8.3, create a MySQL database and user (the app connects to `127.0.0.1`), and turn on SSH Access.
2. Make a deploy key pair (`ssh-keygen -t ed25519 -f deploy_key -N ""`) and add `deploy_key.pub` in hPanel > Advanced > SSH Access > SSH keys.
3. Add the repository secrets listed at the top of the workflow file. `DEPLOY_PATH` is `/home/<user>/domains/<domain>/app`. `APP_ENV_FILE` holds the whole production `.env` (from `.env.example`, with `APP_ENV=production`, `APP_DEBUG=false`, `APP_URL`, `DB_*`, an `APP_KEY` from `php artisan key:generate --show`, `AI_API_KEY`, and `DSA_LANGUAGES=javascript,python,cpp,java`). It is only written when the server has no `.env` yet; after that, edit `.env` on the server.
4. Merge to `main` or run the workflow by hand. The first deploy also loads plans and course content. Later deploys don't, unless you run it by hand with **seed** ticked (that resets edited lessons). The DSA problem bank (`DsaSeeder`) is topped up on every deploy and keeps admin edits. The build downloads the Java compiler from teavm.org; if that fails, Java stays hidden.
5. The first successful deploy moves the old `public_html` to `public_html_backup_<timestamp>` next to it and links `public_html` to the app's `public/` folder. To roll back, remove the link and rename the backup to `public_html`.
6. Register your account in the app, then run Actions > Deploy > Run workflow with your email in **admin_email** to make it admin (or over SSH: `cd ~/domains/<domain>/app && php artisan app:make-admin you@example.com`).
7. Optional, light cron (hPanel > Cron Jobs): `php /home/<user>/domains/<domain>/app/artisan security:prune` once a day.

## Payments and free trial

- New accounts get a free trial (`BILLING_TRIAL_DAYS`, default 7). When it ends, learning pages redirect to **Plan and billing**.
- Plans are one-time purchases that add access days (no auto-renewal, so no recurring-billing webhooks to babysit). Buying again stacks the days on top of current access. Plans and prices are edited in **Admin > Plans**.
- Gateway is set with `BILLING_GATEWAY`:
  - `razorpay`: Standard Checkout. Set `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`, and a webhook to `https://your-domain/webhooks/razorpay` (events `payment.captured`, `order.paid`) with `RAZORPAY_WEBHOOK_SECRET`.
  - `stripe`: Stripe Checkout. Set `STRIPE_SECRET`, and a webhook to `https://your-domain/webhooks/stripe` (event `checkout.session.completed`) with `STRIPE_WEBHOOK_SECRET`.
  - `fake`: completes instantly for local testing. Refused when `APP_ENV=production`.
- Payments are confirmed twice, by the browser return (signature or session check) and by the webhook; fulfilment is idempotent.
- `BILLING_ENFORCE=false` gives everyone full access (handy before payments go live).

## Admin

Open **Admin** in the top bar (staff only). Roles: `learner`, `support` (view everything, suspend learners, review security events) and `admin` (also change roles, grant access, edit plans and lessons).

- **Analytics**: users, active learners, paying users, trial-to-paid conversion, revenue, MRR estimate, daily sign-ups / practice / revenue, funnel, role and country mix. Cached for 10 minutes.
- **Users**: search by name, email or IP; filter by access and role. Per user: profile, access, learning stats, payments, sign-in history, suspend / lift, change role, grant days.
- **Payments**, **Plans**, **Content** (edit lessons), **Audit log** (every staff action with actor and IP).
- **Security**: every sign-in, failed sign-in and blocked attempt with IP, country and network. Flags: first sign-in from a new country, country change within a few hours, many IPs on one account (sharing), many accounts on one IP, failed-login bursts, datacenter / VPN networks, Tor. Mark reviewed or block an IP (optionally for N days).

### Geo lookup

Lookups happen only on sign-in, sign-up and checkout, and are cached per IP, so normal page views cost nothing.

- `GEOIP_DRIVER=ipinfo` with a free [IPinfo Lite](https://ipinfo.io/lite) token in `GEOIP_TOKEN` (country and network).
- `GEOIP_DRIVER=header` behind a CDN that adds a country header (`GEOIP_HEADER`, default `CF-IPCountry`).
- `SECURITY_BLOCKED_COUNTRIES=XX,YY` refuses sign-in and sign-up from those countries.

## Content

Starter curriculum lives in `database/seeders/content/*.php`: 8 tracks, 24 skills, each with a lesson, three multiple-choice questions (easy, medium, hard) and one "explain it" question with a rubric. Role weights per track are in `config/learning.php`. Re-running `ContentSeeder` updates content in place and keeps learner history.

## Not built yet

- Auto-renewing subscriptions, refunds from the admin (refund in the gateway dashboard for now), GST invoices
- Question editing in the admin (lessons are editable; questions are still in the seed files)
- In-browser code execution labs, voice mock interviews, resume / job description upload
- Spaced-repetition cards
