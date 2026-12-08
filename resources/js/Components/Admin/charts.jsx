import { useState } from 'react';

/**
 * Single-series column chart for a daily series. One hue, rounded data-ends on the
 * baseline, 2px gaps between columns, and a hover tooltip per column.
 */
export function DailyColumns({ data, field, label, format = (v) => v }) {
    const [hover, setHover] = useState(null);
    const max = Math.max(1, ...data.map((d) => d[field]));
    const total = data.reduce((s, d) => s + d[field], 0);
    const active = hover !== null ? data[hover] : null;

    return (
        <figure>
            <figcaption className="flex items-baseline justify-between">
                <span className="text-sm font-medium text-gray-800">{label}</span>
                <span className="text-xs tabular-nums text-gray-500">
                    {active ? `${active.date}: ${format(active[field])}` : `30 days: ${format(total)}`}
                </span>
            </figcaption>
            <div
                className="relative mt-3 flex h-32 items-end gap-[2px] border-b border-gray-200"
                onMouseLeave={() => setHover(null)}
                role="img"
                aria-label={`${label}, last 30 days, total ${format(total)}`}
            >
                {data.map((d, i) => (
                    <div
                        key={d.date}
                        className="flex h-full flex-1 items-end"
                        onMouseEnter={() => setHover(i)}
                        title={`${d.date}: ${format(d[field])}`}
                    >
                        <div
                            className={`w-full rounded-t ${hover === i ? 'bg-indigo-700' : 'bg-indigo-500'}`}
                            style={{ height: d[field] > 0 ? `${Math.max(3, (d[field] / max) * 100)}%` : 0 }}
                        />
                    </div>
                ))}
            </div>
            <div className="mt-1 flex justify-between text-[11px] text-gray-400">
                <span>{data[0]?.date}</span>
                <span>{data[data.length - 1]?.date}</span>
            </div>
        </figure>
    );
}

/** Horizontal bars with the value written at the end: funnels, breakdowns. */
export function BarList({ rows, showShareOf = null }) {
    const max = Math.max(1, ...rows.map((r) => r.value));
    if (rows.length === 0) return <p className="text-sm text-gray-500">No data yet.</p>;

    return (
        <ul className="space-y-2.5">
            {rows.map((r) => (
                <li key={r.label} className="text-sm">
                    <div className="flex items-baseline justify-between">
                        <span className="text-gray-700">{r.label}</span>
                        <span className="tabular-nums text-gray-900">
                            {r.value}
                            {showShareOf ? (
                                <span className="ml-1.5 text-xs text-gray-500">
                                    {showShareOf > 0 ? Math.round((r.value / showShareOf) * 100) : 0}%
                                </span>
                            ) : null}
                        </span>
                    </div>
                    <div className="mt-1 h-2 w-full rounded-full bg-gray-100">
                        <div className="h-full rounded-full bg-indigo-500" style={{ width: `${(r.value / max) * 100}%` }} />
                    </div>
                </li>
            ))}
        </ul>
    );
}
