import { useTheme } from '@/theme';

const NEXT = { light: 'dark', dark: 'system', system: 'light' };
const LABEL = { light: 'Light theme', dark: 'Dark theme', system: 'Theme follows your system' };

export default function ThemeToggle({ className = '' }) {
    const [pref, , setPref] = useTheme();

    return (
        <button
            type="button"
            onClick={() => setPref(NEXT[pref])}
            title={`${LABEL[pref]} (click to change)`}
            aria-label={`${LABEL[pref]}. Switch to ${NEXT[pref]}.`}
            className={`inline-flex h-9 w-9 items-center justify-center rounded-md text-gray-500 transition hover:bg-gray-100 hover:text-gray-800 ${className}`}
        >
            {pref === 'light' && (
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="h-5 w-5">
                    <circle cx="12" cy="12" r="4" />
                    <path strokeLinecap="round" d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4l1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
                </svg>
            )}
            {pref === 'dark' && (
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="h-5 w-5">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M21 12.8A9 9 0 1111.2 3a7 7 0 009.8 9.8z" />
                </svg>
            )}
            {pref === 'system' && (
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="h-5 w-5">
                    <rect x="3" y="4" width="18" height="12" rx="2" />
                    <path strokeLinecap="round" d="M8 20h8m-4-4v4" />
                </svg>
            )}
        </button>
    );
}
