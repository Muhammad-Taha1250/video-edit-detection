import { useState, useRef, useEffect, useCallback } from "react";

interface CompareSliderProps {
  beforeUrl: string;
  afterUrl: string;
  beforeLabel?: string;
  afterLabel?: string;
  className?: string;
}

/**
 * Before/After comparison slider.
 * Drag the handle to reveal the "before" image on the left side.
 */
export function CompareSlider({
  beforeUrl,
  afterUrl,
  beforeLabel = "Before",
  afterLabel = "After",
  className = "",
}: CompareSliderProps) {
  const [pct, setPct] = useState(50);
  const containerRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const clamp = (v: number) => Math.max(0, Math.min(100, v));

  const updateFromClientX = useCallback((clientX: number) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;
    setPct(clamp(((clientX - rect.left) / rect.width) * 100));
  }, []);

  const onMouseDown = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    dragging.current = true;
    updateFromClientX(e.clientX);
  }, [updateFromClientX]);

  const onTouchStart = useCallback((e: React.TouchEvent) => {
    dragging.current = true;
    updateFromClientX(e.touches[0].clientX);
  }, [updateFromClientX]);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!dragging.current) return;
      updateFromClientX(e.clientX);
    };
    const onTouchMove = (e: TouchEvent) => {
      if (!dragging.current) return;
      updateFromClientX(e.touches[0].clientX);
    };
    const onUp = () => { dragging.current = false; };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup",   onUp);
    window.addEventListener("touchmove", onTouchMove, { passive: true });
    window.addEventListener("touchend",  onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup",   onUp);
      window.removeEventListener("touchmove", onTouchMove);
      window.removeEventListener("touchend",  onUp);
    };
  }, [updateFromClientX]);

  return (
    <div
      ref={containerRef}
      className={`relative overflow-hidden select-none rounded-xl bg-black ${className}`}
      onMouseDown={onMouseDown}
      onTouchStart={onTouchStart}
      style={{ cursor: "col-resize" }}
      aria-label="Before/after comparison slider"
      role="img"
    >
      {/* After (base layer) */}
      <img src={afterUrl} alt={afterLabel} className="w-full block" draggable={false} />

      {/* Before (clipped) */}
      <div
        className="absolute inset-0 overflow-hidden"
        style={{ clipPath: `inset(0 ${100 - pct}% 0 0)` }}
      >
        <img src={beforeUrl} alt={beforeLabel} className="w-full block" draggable={false} />
      </div>

      {/* Labels */}
      <div
        className="absolute top-2 left-2 text-[11px] font-semibold bg-black/60
                   text-white px-2 py-0.5 rounded select-none pointer-events-none"
      >
        {beforeLabel}
      </div>
      <div
        className="absolute top-2 right-2 text-[11px] font-semibold bg-black/60
                   text-white px-2 py-0.5 rounded select-none pointer-events-none"
      >
        {afterLabel}
      </div>

      {/* Divider handle */}
      <div
        className="absolute inset-y-0 w-0.5 bg-white/80 shadow-[0_0_8px_rgba(0,0,0,0.6)]
                   pointer-events-none"
        style={{ left: `${pct}%` }}
      >
        {/* Circle handle */}
        <div
          className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2
                     size-8 rounded-full bg-white shadow-lg flex items-center justify-center"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" className="text-slate-700" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M5 8H2m9 0h3M6 5l-3 3 3 3M10 5l3 3-3 3" />
          </svg>
        </div>
      </div>

      {/* Range input for keyboard/screen-reader control */}
      <input
        type="range"
        min="0"
        max="100"
        value={pct}
        onChange={e => setPct(Number(e.target.value))}
        className="absolute inset-0 w-full h-full opacity-0 cursor-col-resize"
        aria-label="Comparison slider position"
        aria-valuenow={pct}
        aria-valuemin={0}
        aria-valuemax={100}
      />
    </div>
  );
}
