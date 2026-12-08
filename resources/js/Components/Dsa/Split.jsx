import { useCallback, useRef } from 'react';

/**
 * A draggable divider. Reports the new size of the panel before it (in % of the container for
 * vertical splits, in px from the container's bottom edge for horizontal ones).
 */
export default function Splitter({ direction = 'vertical', containerRef, onResize, min, max, label }) {
    const dragging = useRef(false);

    const onPointerDown = useCallback(
        (e) => {
            e.preventDefault();
            dragging.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            document.body.style.userSelect = 'none';
            document.body.style.cursor = direction === 'vertical' ? 'col-resize' : 'row-resize';
        },
        [direction],
    );

    const onPointerMove = useCallback(
        (e) => {
            if (!dragging.current || !containerRef.current) return;
            const box = containerRef.current.getBoundingClientRect();
            const raw = direction === 'vertical'
                ? ((e.clientX - box.left) / box.width) * 100
                : box.bottom - e.clientY;
            onResize(Math.min(max, Math.max(min, raw)));
        },
        [containerRef, direction, max, min, onResize],
    );

    const stop = useCallback(() => {
        dragging.current = false;
        document.body.style.userSelect = '';
        document.body.style.cursor = '';
    }, []);

    const onKeyDown = (e) => {
        const step = direction === 'vertical' ? 2 : 24;
        const keys = direction === 'vertical' ? ['ArrowLeft', 'ArrowRight'] : ['ArrowDown', 'ArrowUp'];
        if (!keys.includes(e.key)) return;
        e.preventDefault();
        onResize((current) => Math.min(max, Math.max(min, current + (e.key === keys[1] ? step : -step))));
    };

    const vertical = direction === 'vertical';
    return (
        <div
            role="separator"
            aria-orientation={vertical ? 'vertical' : 'horizontal'}
            aria-label={label}
            tabIndex={0}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={stop}
            onPointerCancel={stop}
            onKeyDown={onKeyDown}
            className={`group relative z-10 flex shrink-0 items-center justify-center focus:outline-none ${
                vertical ? 'w-2 cursor-col-resize' : 'h-2 cursor-row-resize'
            }`}
        >
            <div
                className={`rounded-full bg-gray-300 transition group-hover:bg-indigo-400 group-focus:bg-indigo-500 group-active:bg-indigo-500 ${
                    vertical ? 'h-10 w-1' : 'h-1 w-10'
                }`}
            />
        </div>
    );
}
