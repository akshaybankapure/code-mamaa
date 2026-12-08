<?php

namespace App\Services\Library;

/**
 * Prompts for generating library pages. Each section has its own brief so pages are
 * substantial, structured for the search intent behind them, and different from each other.
 */
class Prompts
{
    public const SYSTEM = <<<'TXT'
You are a principal machine learning engineer and an experienced technical interviewer who writes reference material for senior engineers preparing for ML engineer, AI/LLM engineer and data scientist interviews.

House rules:
- Be technically precise. Prefer standard, textbook-correct statements. If something depends on context or is debated, say so in one sentence instead of guessing. Never invent statistics, benchmark numbers, paper results, dates, company practices or quotes.
- Write for an experienced software engineer: skip fluff, define terms once, use concrete numbers in worked examples.
- British/American neutral plain English, short paragraphs, active voice. No marketing tone, no emojis, no "In this article", no "In conclusion", no "As an AI".
- Markdown only. Never write a level-1 heading (#): the page title is added separately. Use ## for sections and ### for sub-sections. Where the brief gives a heading in quotes, write exactly the quoted text as the heading; the text after the colon is guidance for you, never part of the heading.
- Maths: write formulas in inline code or plain text such as `softmax(z)_i = exp(z_i) / sum_j exp(z_j)`. Do not use LaTeX or $ delimiters.
- Code: Python 3 (NumPy, pandas, scikit-learn or PyTorch where natural) in fenced ```python blocks; keep snippets short, correct and runnable.
- Internal links: you may link to pages from the provided list using exactly the given path, e.g. [bias-variance trade-off](/library/concepts/bias-variance-tradeoff/). Do not link to any other internal path. Do not include external links.
TXT;

    /** @var array<string, string> */
    public const SECTION_BRIEFS = [
        'concepts' => <<<'TXT'
Write an in-depth concept explainer (1,100 to 1,700 words of body text). Use these sections, in this order, with these exact ## headings unless a heading truly does not apply:
1. An opening paragraph (no heading) of 2 to 3 sentences that directly answers "what is it and why does it matter". This paragraph is used as the page summary.
2. ## Intuition
3. "## How it works": mechanics and the key formulas in plain text, step by step
4. "## Worked example": concrete numbers and/or a short Python snippet
5. "## When to use it and trade-offs": include a small markdown table if it helps
6. ## Common mistakes
7. "## How interviewers test this": what they ask, what a strong answer covers, typical follow-ups
8. "## Frequently asked questions": {faqs} questions as ### headings, each answered in 2 to 4 sentences.
TXT,
        'interview-questions' => <<<'TXT'
Write an interview question bank for this topic (1,400 to 2,200 words). Structure:
1. An opening paragraph (no heading) of 2 to 3 sentences: which roles get asked about this topic, at what depth, and how to use the page.
2. "## What interviewers are looking for": a short bullet list
3. "## Interview questions and answers": {faqs} questions as ### headings, ordered from fundamentals to senior-level. Mix conceptual, applied/debugging and design questions. Under each question give a model answer of 60 to 160 words a strong candidate would say, then a line starting with "**Follow-up:**" naming one likely follow-up question.
4. "## Red flags in answers": a bullet list of common wrong or weak answers and why they are weak
TXT,
        'dsa-patterns' => <<<'TXT'
Write a coding-interview pattern guide (1,000 to 1,600 words). Structure:
1. An opening paragraph (no heading) of 2 to 3 sentences: what the pattern is and what kind of problem it turns from brute force into an efficient solution.
2. "## How to recognise it": signals in the problem statement, as bullets
3. "## The core idea": with the invariant that makes it correct
4. "## Template": a clean, commented Python template, then one sentence per variant
5. "## Complexity": time and space, and why
6. "## Classic problems": 6 to 8 well-known problem types this pattern solves; describe each in one or two sentences in your own words and give the key insight; do not reproduce any problem statement verbatim and do not name any website
7. "## Common bugs": off-by-one, edge cases, mutation pitfalls
8. "## Frequently asked questions": {faqs} questions as ### headings, each answered in 2 to 4 sentences.
TXT,
        'cheat-sheets' => <<<'TXT'
Write a dense revision cheat sheet (700 to 1,300 words) that someone could read the night before an interview. Structure:
1. An opening paragraph (no heading) of 2 sentences saying what the sheet covers.
2. 4 to 7 ## sections. Favour markdown tables, compact bullet lists, formulas in inline code and very short code snippets over prose. Include sensible defaults, rules of thumb (labelled as rules of thumb) and "use X when ..." guidance.
3. "## Quick self-test": 5 short questions and one-line answers as a bullet list.
{faqs_line}
TXT,
        'compare' => <<<'TXT'
Write a side-by-side comparison (900 to 1,400 words). Structure:
1. An opening paragraph (no heading) of 2 to 3 sentences giving the one-line difference and when each one wins.
2. "## At a glance": a markdown table comparing at least 7 dimensions
3. One ## section explaining each side in depth (what it is, how it works, strengths, weaknesses)
4. "## When to choose which": decision guidance with concrete scenarios
5. "## How to answer this in an interview": a model 90-second answer in a blockquote
6. "## Frequently asked questions": {faqs} questions as ### headings, each answered in 2 to 4 sentences.
TXT,
        'glossary' => <<<'TXT'
Write a glossary entry (350 to 600 words). Structure:
1. An opening paragraph (no heading) with a precise 1 to 2 sentence definition. This is used as the summary.
2. "## Explanation": 2 short paragraphs going one level deeper, with a formula in plain text if one exists
3. "## Example": a concrete example with numbers or a tiny code snippet
4. "## Why it matters in interviews": 2 to 4 sentences
5. "## Related terms": a bullet list of 3 to 6 related terms, each with a one-line distinction
{faqs_line}
TXT,
    ];

    /**
     * @param  array<string, mixed>  $topic  {section, slug, title, track, angle?}
     * @param  list<array{title: string, path: string}>  $linkable
     */
    public static function draft(array $topic, array $sectionConfig, array $linkable): array
    {
        [$minFaq, $maxFaq] = $sectionConfig['faqs'];
        $faqs = $maxFaq > 0 ? max($minFaq, min($maxFaq, $minFaq + 2)).' to '.$maxFaq : '0';
        $brief = str_replace(
            ['{faqs}', '{faqs_line}'],
            [$faqs, $maxFaq > 0 ? "Optionally end with \"## Frequently asked questions\": up to {$maxFaq} questions as ### headings, each answered in 2 to 3 sentences." : ''],
            self::SECTION_BRIEFS[$topic['section']],
        );
        $links = collect($linkable)->take(40)->map(fn ($l) => "- {$l['title']}: {$l['path']}")->implode("\n");
        $angle = ! empty($topic['angle']) ? "\nAngle / scope: {$topic['angle']}" : '';
        $track = config('library.tracks')[$topic['track'] ?? ''] ?? 'general';

        $user = <<<TXT
Page title: {$topic['title']}
Section: {$sectionConfig['label']}
Track: {$track}{$angle}

{$brief}

Pages you may link to (use 2 to 5 of them where genuinely useful, inline in the text):
{$links}

Reply in exactly this format and nothing else:
DESCRIPTION: <a 140 to 160 character meta description that states what the reader will learn; no quotes, no title repetition>
===
<the markdown body>
TXT;

        return [['role' => 'system', 'content' => self::SYSTEM], ['role' => 'user', 'content' => $user]];
    }

    public static function fixStructure(array $messages, string $reply, array $problems): array
    {
        return [...$messages,
            ['role' => 'assistant', 'content' => $reply],
            ['role' => 'user', 'content' => "Your reply has these problems:\n- ".implode("\n- ", $problems)."\n\nRewrite the whole page fixing them, in the same exact format (DESCRIPTION line, ===, markdown body)."],
        ];
    }

    public static function review(string $title, string $body): array
    {
        $user = <<<TXT
You are reviewing a page titled "{$title}" before it is published to thousands of engineers preparing for interviews. Check it line by line for:
1. Technical errors: wrong definitions, wrong formulas, wrong complexity, wrong defaults, code that would not run or gives the wrong result, misleading simplifications.
2. Invented facts: specific statistics, benchmark numbers, dates, paper claims or company practices that are not well-established.
3. Contradictions, padding or repeated content.

Ignore style preferences. Only report real problems.

Reply with JSON only, no prose:
{"verdict": "pass" or "fix", "issues": [{"quote": "<short exact quote>", "problem": "<what is wrong>", "fix": "<the correct statement>"}]}

PAGE:
{$body}
TXT;

        return [['role' => 'system', 'content' => 'You are a meticulous technical reviewer for machine learning, statistics and algorithms content. You only flag genuine errors.'], ['role' => 'user', 'content' => $user]];
    }

    /**
     * One call that reviews the page and, only if it finds real errors, returns the corrected page.
     * Cheaper than separate review and revise calls on rate-limited plans.
     */
    public static function reviewAndFix(string $title, string $body): array
    {
        $user = <<<TXT
You are reviewing a page titled "{$title}" before it is published to engineers preparing for interviews. Check it line by line for:
1. Technical errors: wrong definitions, formulas, complexities or defaults; code that would not run or gives the wrong result; misleading simplifications.
2. Invented facts: specific statistics, benchmark numbers, dates, paper claims or company practices that are not well established.
3. Contradictions.
Ignore style. Only act on real errors.

If there are none, reply with exactly one line:
VERDICT: pass

Otherwise reply in exactly this format:
VERDICT: fixed
ISSUES:
- <short quote>: <what was wrong and the correction>
===
<the complete corrected page in markdown: identical to the original except for the corrected passages>

PAGE:
{$body}
TXT;

        return [['role' => 'system', 'content' => 'You are a meticulous technical reviewer and editor for machine learning, statistics and algorithms content. You only change genuine errors.'], ['role' => 'user', 'content' => $user]];
    }

    /** @param  list<array{quote?: string, problem?: string, fix?: string}>  $issues */
    public static function revise(array $draftMessages, string $reply, array $issues): array
    {
        $list = collect($issues)->map(fn ($i) => '- "'.($i['quote'] ?? '').'": '.($i['problem'] ?? '').' Fix: '.($i['fix'] ?? ''))->implode("\n");

        return [...$draftMessages,
            ['role' => 'assistant', 'content' => $reply],
            ['role' => 'user', 'content' => "A technical reviewer found these problems:\n{$list}\n\nRewrite the whole page with every problem corrected and nothing else changed, in the same exact format (DESCRIPTION line, ===, markdown body)."],
        ];
    }

    /** @param  list<string>  $existingTitles */
    public static function topics(string $section, array $sectionConfig, string $trackLabel, int $count, array $existingTitles): array
    {
        $existing = $existingTitles ? "Already covered (do not repeat or near-duplicate these):\n- ".implode("\n- ", array_slice($existingTitles, 0, 150)) : 'Nothing is covered yet.';
        $user = <<<TXT
Propose {$count} page topics for the "{$sectionConfig['label']}" section of a free interview-prep library, track "{$trackLabel}".
Section purpose: {$sectionConfig['intro']}

Pick topics people actually search for when preparing for ML engineer, AI/LLM engineer or data scientist interviews, from the most fundamental to advanced. Each topic must be distinct enough to deserve its own page (no two topics that would produce mostly the same text).
Titles: natural search phrasing, under 65 characters (for example "Bias-variance trade-off explained", "Gradient boosting interview questions", "L1 vs L2 regularization", "Sliding window pattern"). Slugs: lowercase, hyphenated, under 60 characters.

{$existing}

Reply with JSON only: {"topics": [{"title": "...", "slug": "...", "angle": "<one sentence on scope, to keep it distinct>"}]}
TXT;

        return [['role' => 'system', 'content' => self::SYSTEM], ['role' => 'user', 'content' => $user]];
    }
}
