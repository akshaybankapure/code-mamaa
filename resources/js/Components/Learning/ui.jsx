export function Card({ className = '', children }) {
    return (
        <div className={`rounded-xl border border-gray-200 bg-white p-6 shadow-sm ${className}`}>
            {children}
        </div>
    );
}

export function PageShell({ children, narrow = false }) {
    return (
        <div className="py-10">
            <div className={`mx-auto space-y-6 px-4 sm:px-6 lg:px-8 ${narrow ? 'max-w-3xl' : 'max-w-7xl'}`}>
                {children}
            </div>
        </div>
    );
}

export function Header({ title, subtitle }) {
    return (
        <div>
            <h2 className="text-xl font-semibold leading-tight text-gray-900">{title}</h2>
            {subtitle && <p className="mt-1 text-sm text-gray-500">{subtitle}</p>}
        </div>
    );
}

export function scoreColor(score) {
    if (score === null || score === undefined) return 'bg-gray-300';
    if (score >= 75) return 'bg-emerald-500';
    if (score >= 50) return 'bg-amber-500';
    return 'bg-rose-500';
}

export function Meter({ value, label, sublabel, emptyLabel = 'Not assessed' }) {
    return (
        <div>
            <div className="flex items-baseline justify-between text-sm">
                <span className="font-medium text-gray-800">{label}</span>
                <span className="tabular-nums text-gray-600">
                    {value === null || value === undefined ? emptyLabel : `${value}%`}
                </span>
            </div>
            {sublabel && <div className="text-xs text-gray-500">{sublabel}</div>}
            <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-gray-100">
                <div className={`h-full rounded-full ${scoreColor(value)}`} style={{ width: `${value ?? 0}%` }} />
            </div>
        </div>
    );
}

export function Badge({ children, tone = 'gray' }) {
    const tones = {
        gray: 'bg-gray-100 text-gray-700',
        indigo: 'bg-indigo-100 text-indigo-700',
        green: 'bg-emerald-100 text-emerald-700',
        amber: 'bg-amber-100 text-amber-800',
        rose: 'bg-rose-100 text-rose-700',
    };
    return (
        <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${tones[tone]}`}>
            {children}
        </span>
    );
}

export const DIFFICULTY = { 1: 'Easy', 2: 'Medium', 3: 'Hard' };

export function McqOptions({ options, selected, onSelect, correctIndex = null, disabled = false }) {
    return (
        <div className="space-y-2">
            {options.map((option, i) => {
                let style = 'border-gray-200 hover:border-indigo-400';
                if (selected === i) style = 'border-indigo-500 ring-2 ring-indigo-200';
                if (correctIndex !== null) {
                    if (i === correctIndex) style = 'border-emerald-500 bg-emerald-50';
                    else if (i === selected) style = 'border-rose-400 bg-rose-50';
                    else style = 'border-gray-200 opacity-70';
                }
                return (
                    <button
                        key={i}
                        type="button"
                        disabled={disabled}
                        onClick={() => onSelect(i)}
                        className={`flex w-full items-start gap-3 rounded-lg border px-4 py-3 text-left text-sm text-gray-800 transition ${style}`}
                    >
                        <span className="mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-gray-300 text-xs font-semibold text-gray-500">
                            {String.fromCharCode(65 + i)}
                        </span>
                        <span>{option}</span>
                    </button>
                );
            })}
        </div>
    );
}

export function ExplanationFeedback({ feedback }) {
    return (
        <div className="space-y-3 rounded-lg border border-gray-200 bg-gray-50 p-4 text-sm">
            <div className="flex items-center gap-3">
                <span className="text-2xl font-semibold tabular-nums text-gray-900">{feedback.score}%</span>
                {feedback.mastery !== undefined && (
                    <span className="text-gray-500">Skill mastery now {feedback.mastery}%</span>
                )}
            </div>
            {feedback.comment && <p className="text-gray-700">{feedback.comment}</p>}
            {feedback.covered?.length > 0 && (
                <div>
                    <div className="font-medium text-emerald-700">You covered</div>
                    <ul className="ml-5 list-disc text-gray-700">
                        {feedback.covered.map((p) => <li key={p}>{p}</li>)}
                    </ul>
                </div>
            )}
            {feedback.missed?.length > 0 && (
                <div>
                    <div className="font-medium text-rose-700">Add next time</div>
                    <ul className="ml-5 list-disc text-gray-700">
                        {feedback.missed.map((p) => <li key={p}>{p}</li>)}
                    </ul>
                </div>
            )}
        </div>
    );
}
