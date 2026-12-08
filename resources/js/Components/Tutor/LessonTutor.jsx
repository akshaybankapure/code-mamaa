import { useEffect, useRef, useState } from 'react';
import TutorChat from './TutorChat';

// Floating "Ask the AI tutor" button and side drawer for lesson pages. Selecting text in the
// lesson offers "Explain this with AI".
export default function LessonTutor({ skill }) {
    const [open, setOpenState] = useState(false);
    const [mounted, setMounted] = useState(false);
    const setOpen = (v) => { setOpenState(v); if (v) setMounted(true); };
    const [selection, setSelection] = useState('');
    const [bubble, setBubble] = useState(null);
    const picked = useRef('');

    useEffect(() => {
        const onUp = () => {
            const sel = window.getSelection();
            const text = sel?.toString().trim() ?? '';
            if (text.length < 8 || text.length > 1500 || !sel.anchorNode?.parentElement?.closest('[data-lesson-body]')) {
                setBubble(null);
                return;
            }
            const rect = sel.getRangeAt(0).getBoundingClientRect();
            picked.current = text;
            setBubble({ x: rect.left + rect.width / 2, y: rect.top });
        };
        document.addEventListener('mouseup', onUp);
        return () => document.removeEventListener('mouseup', onUp);
    }, []);

    const explainSelection = () => {
        setSelection(picked.current);
        setBubble(null);
        setOpen(true);
    };

    return (
        <>
            {bubble && (
                <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={explainSelection}
                    style={{ left: bubble.x, top: bubble.y - 44 }}
                    className="fixed z-40 -translate-x-1/2 rounded-full bg-gray-900 px-3 py-1.5 text-xs font-semibold text-white shadow-lg hover:bg-indigo-600"
                >
                    ✦ Explain this with AI
                </button>
            )}

            {!open && (
                <button
                    type="button"
                    onClick={() => setOpen(true)}
                    className="fixed bottom-6 right-6 z-40 flex items-center gap-2 rounded-full bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-xl shadow-indigo-600/30 hover:bg-indigo-500"
                >
                    <span className="text-base">✦</span> Ask the AI tutor
                </button>
            )}

            <div className={`fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-gray-200 bg-white shadow-2xl transition-transform duration-200 ${open ? 'translate-x-0' : 'translate-x-full'}`}>
                <div className="flex items-center justify-between border-b border-gray-100 px-4 py-3">
                    <div>
                        <div className="text-sm font-semibold text-gray-900">AI tutor</div>
                        <div className="text-xs text-gray-500">{skill.name}</div>
                    </div>
                    <button type="button" onClick={() => setOpen(false)} className="rounded p-1 text-gray-400 hover:bg-gray-100 hover:text-gray-700" aria-label="Close tutor">✕</button>
                </div>
                {mounted && (
                    <TutorChat
                        key={selection}
                        endpoint={route('tutor.lesson', skill.slug)}
                        intro={selection
                            ? `You selected: “${selection.slice(0, 160)}${selection.length > 160 ? '…' : ''}”. Tap "Explain the selection" or ask your own question.`
                            : 'I know this lesson. Ask me anything, or tap a shortcut: a simpler explanation, a worked example, a quick quiz, or how interviewers ask it.'}
                        extra={() => ({ selection })}
                        actions={[
                            ...(selection ? [{ mode: 'selection', label: 'Explain the selection' }] : []),
                            { mode: 'simpler', label: 'Explain it simpler' },
                            { mode: 'example', label: 'Show an example' },
                            { mode: 'quiz', label: 'Quiz me' },
                            { mode: 'interview', label: 'How is it asked?' },
                        ]}
                        compact
                    />
                )}
            </div>
        </>
    );
}
