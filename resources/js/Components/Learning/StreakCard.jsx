import { Link } from '@inertiajs/react';

const DIFF = { 1: ['Easy', 'text-emerald-600'], 2: ['Medium', 'text-amber-600'], 3: ['Hard', 'text-rose-600'] };

function level(count) {
    if (count === 0) return 'bg-gray-100 dark:bg-white/5';
    if (count < 3) return 'bg-indigo-200 dark:bg-indigo-900';
    if (count < 6) return 'bg-indigo-400 dark:bg-indigo-700';
    if (count < 10) return 'bg-indigo-500';
    return 'bg-indigo-700 dark:bg-indigo-400';
}

function Heatmap({ days }) {
    // Columns are weeks (Monday first), rows are weekdays.
    const weeks = [];
    for (let i = 0; i < days.length; i += 7) weeks.push(days.slice(i, i + 7));
    const months = weeks.map((w, i) => {
        const m = new Date(`${w[0].date}T00:00:00`).toLocaleString(undefined, { month: 'short' });
        const prev = i > 0 ? new Date(`${weeks[i - 1][0].date}T00:00:00`).toLocaleString(undefined, { month: 'short' }) : null;
        return m !== prev ? m : '';
    });
    const today = days[days.length - 1]?.date;

    return (
        <div className="overflow-x-auto pr-3">
            <div className="inline-flex flex-col gap-1">
                <div className="flex gap-1 pl-7 text-[10px] text-gray-400">
                    {months.map((m, i) => <span key={i} className="w-4 whitespace-nowrap">{m}</span>)}
                </div>
                <div className="flex gap-1">
                    <div className="flex w-6 flex-col gap-1 text-[10px] leading-4 text-gray-400">
                        {['Mon', '', 'Wed', '', 'Fri', '', ''].map((d, i) => <span key={i} className="h-4">{d}</span>)}
                    </div>
                    {weeks.map((w, i) => (
                        <div key={i} className="flex flex-col gap-1">
                            {w.map((d) => (
                                <span
                                    key={d.date}
                                    title={`${d.count} ${d.count === 1 ? 'activity' : 'activities'} on ${new Date(`${d.date}T00:00:00`).toLocaleDateString()}`}
                                    className={`h-4 w-4 rounded-[3px] ${level(d.count)} ${d.date === today ? 'ring-2 ring-indigo-400 ring-offset-1 dark:ring-offset-transparent' : ''}`}
                                />
                            ))}
                        </div>
                    ))}
                </div>
                <div className="mt-1 flex items-center justify-end gap-1 text-[10px] text-gray-400">
                    Less {[0, 1, 4, 8, 12].map((c) => <span key={c} className={`h-2.5 w-2.5 rounded-sm ${level(c)}`} />)} More
                </div>
            </div>
        </div>
    );
}

function GoalRing({ done, goal }) {
    const size = 84;
    const stroke = 9;
    const r = (size - stroke) / 2;
    const c = 2 * Math.PI * r;
    const pct = Math.min(1, goal ? done / goal : 0);
    const met = done >= goal;
    return (
        <div className="relative" style={{ width: size, height: size }}>
            <svg width={size} height={size} className="-rotate-90">
                <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth={stroke} className="stroke-gray-100 dark:stroke-white/10" />
                <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth={stroke} strokeLinecap="round" strokeDasharray={c} strokeDashoffset={c * (1 - pct)} className={met ? 'stroke-emerald-500' : 'stroke-indigo-500'} />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
                <span className="text-xl font-bold tabular-nums text-gray-900">{Math.min(done, 99)}<span className="text-sm font-medium text-gray-400">/{goal}</span></span>
            </div>
        </div>
    );
}

export default function StreakCard({ activity, dailyProblem, nextLesson }) {
    const { streak, longest, today, goal, active_30: active30 } = activity;
    const met = today >= goal;
    const atRisk = streak > 0 && today === 0;

    return (
        <section className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm">
            <div className="grid items-center gap-6 p-6 lg:grid-cols-[auto_1fr_auto]">
                <div className="flex items-center gap-4">
                    <div className={`flex h-16 w-16 items-center justify-center rounded-2xl text-3xl ${streak > 0 ? 'bg-gradient-to-br from-amber-400 to-orange-500 shadow-lg shadow-orange-500/30' : 'bg-gray-100 grayscale'}`}>
                        <span aria-hidden>🔥</span>
                    </div>
                    <div>
                        <div className="text-3xl font-bold tabular-nums text-gray-900">{streak} <span className="text-base font-medium text-gray-500">day{streak === 1 ? '' : 's'}</span></div>
                        <div className="text-sm text-gray-500">Current streak · best {longest}</div>
                        <div className={`mt-1 text-xs font-medium ${atRisk ? 'text-orange-600' : 'text-gray-400'}`}>
                            {atRisk ? 'Do one thing today to keep it going' : streak === 0 ? 'Answer one question to start a streak' : `Active ${active30} of the last 30 days`}
                        </div>
                    </div>
                </div>

                <div className="flex items-center gap-4 border-gray-100 lg:border-l lg:pl-6">
                    <GoalRing done={today} goal={goal} />
                    <div>
                        <div className="text-sm font-semibold text-gray-900">Today's goal</div>
                        <div className="text-sm text-gray-500">{met ? 'Done. Nice work.' : `${goal - today} more to go`}</div>
                        <div className="mt-1 max-w-[13rem] text-xs text-gray-400">Questions, coding, mock answers and library reads all count</div>
                    </div>
                </div>

                <div className="border-gray-100 lg:border-l lg:pl-6">
                    <div className="mb-2 flex items-baseline justify-between">
                        <span className="text-sm font-semibold text-gray-900">Last 12 weeks</span>
                        <span className="text-xs text-gray-500">{activity.total_12w} activities</span>
                    </div>
                    <Heatmap days={activity.days} />
                </div>
            </div>

            {(dailyProblem || nextLesson) && (
                <div className={`grid border-t border-gray-100 bg-gray-50 ${dailyProblem && nextLesson ? "sm:grid-cols-2" : ""}`}>
                    {nextLesson && (
                        <Link href={nextLesson.href} className="group flex items-center gap-3 px-6 py-3 hover:bg-white">
                            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-100 text-sm text-indigo-700">📘</span>
                            <div className="min-w-0">
                                <div className="text-xs font-medium uppercase tracking-wide text-gray-500">Next lesson</div>
                                <div className="truncate text-sm font-semibold text-gray-900 group-hover:text-indigo-700">{nextLesson.label.replace(/^Learn: /, '')}</div>
                            </div>
                            <span className="ml-auto text-gray-400 group-hover:text-indigo-600">→</span>
                        </Link>
                    )}
                    {dailyProblem && (
                        <Link href={route("dsa.show", dailyProblem.slug)} className={`group flex items-center gap-3 px-6 py-3 hover:bg-white ${nextLesson ? "sm:border-l sm:border-gray-100" : ""}`}>
                            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-100 text-sm text-emerald-700">⌨</span>
                            <div className="min-w-0">
                                <div className="text-xs font-medium uppercase tracking-wide text-gray-500">Problem of the day</div>
                                <div className="truncate text-sm font-semibold text-gray-900 group-hover:text-indigo-700">
                                    {dailyProblem.title} <span className={`ml-1 text-xs font-medium ${DIFF[dailyProblem.difficulty]?.[1]}`}>{DIFF[dailyProblem.difficulty]?.[0]}</span>
                                </div>
                            </div>
                            <span className="ml-auto text-gray-400 group-hover:text-indigo-600">→</span>
                        </Link>
                    )}
                </div>
            )}
        </section>
    );
}
