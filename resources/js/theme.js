import { useEffect, useState } from 'react';

// Light / dark / system theme, saved in the browser. The blade layout applies it before first
// paint; this module keeps it in sync afterwards and lets components react to changes.
const KEY = 'theme';
const EVENT = 'themechange';
const media = () => window.matchMedia('(prefers-color-scheme: dark)');

export function getThemePreference() {
    const t = window.localStorage.getItem(KEY);
    return t === 'light' || t === 'dark' ? t : 'system';
}

export function isDarkResolved(pref = getThemePreference()) {
    return pref === 'dark' || (pref === 'system' && media().matches);
}

function apply() {
    const dark = isDarkResolved();
    document.documentElement.classList.toggle('dark', dark);
    document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
    window.dispatchEvent(new Event(EVENT));
}

export function setThemePreference(pref) {
    if (pref === 'system') window.localStorage.removeItem(KEY);
    else window.localStorage.setItem(KEY, pref);
    apply();
}

let listening = false;
function listenToSystem() {
    if (listening) return;
    listening = true;
    media().addEventListener('change', () => getThemePreference() === 'system' && apply());
    window.addEventListener('storage', (e) => e.key === KEY && apply());
}

/** [preference, isDark, setPreference] */
export function useTheme() {
    const read = () => ({ pref: getThemePreference(), dark: isDarkResolved() });
    const [state, setState] = useState(read);
    useEffect(() => {
        listenToSystem();
        const update = () => setState(read());
        window.addEventListener(EVENT, update);
        return () => window.removeEventListener(EVENT, update);
    }, []);
    return [state.pref, state.dark, setThemePreference];
}
