import { useEffect, useState, useCallback, useRef } from "react";
import { X, ChevronLeft, ChevronRight } from "lucide-react";

export interface LightboxFrame {
  url: string;
  label: string;
  frame: number;
}

interface FrameLightboxProps {
  frames: LightboxFrame[];
  initialIndex: number;
  open: boolean;
  onClose: () => void;
}

export function FrameLightbox({ frames, initialIndex, open, onClose }: FrameLightboxProps) {
  const [idx, setIdx] = useState(initialIndex);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  // Sync index when opener changes
  useEffect(() => { setIdx(initialIndex); }, [initialIndex]);

  // Focus management + keyboard
  useEffect(() => {
    if (!open) return;
    closeButtonRef.current?.focus();

    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape")       { e.preventDefault(); onClose(); }
      if (e.key === "ArrowLeft")    { e.preventDefault(); setIdx(i => Math.max(0, i - 1)); }
      if (e.key === "ArrowRight")   { e.preventDefault(); setIdx(i => Math.min(frames.length - 1, i + 1)); }
    };
    document.addEventListener("keydown", handler);
    return () => document.removeEventListener("keydown", handler);
  }, [open, frames.length, onClose]);

  if (!open || frames.length === 0) return null;

  const current = frames[idx];

  return (
    // Overlay
    <div
      className="fixed inset-0 z-[100] flex items-center justify-center bg-black/85 backdrop-blur-sm"
      onClick={e => { if (e.target === e.currentTarget) onClose(); }}
      role="dialog"
      aria-modal="true"
      aria-label="Frame lightbox"
    >
      {/* Close button */}
      <button
        ref={closeButtonRef}
        onClick={onClose}
        className="absolute top-4 right-4 z-10 p-2 rounded-full bg-white/10 text-white
                   hover:bg-white/20 focus-visible:outline-2 focus-visible:outline-white
                   transition-colors"
        aria-label="Close lightbox"
      >
        <X className="size-5" />
      </button>

      {/* Prev button */}
      {idx > 0 && (
        <button
          onClick={() => setIdx(i => i - 1)}
          className="absolute left-4 p-3 rounded-full bg-white/10 text-white
                     hover:bg-white/20 focus-visible:outline-2 focus-visible:outline-white
                     transition-colors"
          aria-label="Previous frame"
        >
          <ChevronLeft className="size-6" />
        </button>
      )}

      {/* Next button */}
      {idx < frames.length - 1 && (
        <button
          onClick={() => setIdx(i => i + 1)}
          className="absolute right-4 p-3 rounded-full bg-white/10 text-white
                     hover:bg-white/20 focus-visible:outline-2 focus-visible:outline-white
                     transition-colors"
          aria-label="Next frame"
        >
          <ChevronRight className="size-6" />
        </button>
      )}

      {/* Image panel */}
      <div className="max-w-4xl w-full mx-16 space-y-3">
        <div className="rounded-xl overflow-hidden bg-black border border-white/10 shadow-2xl">
          <img
            key={current.url}
            src={current.url}
            alt={current.label}
            className="w-full max-h-[70vh] object-contain"
          />
        </div>

        {/* Caption + counter */}
        <div className="flex items-center justify-between text-white/80 text-sm px-1">
          <span className="font-medium">{current.label}</span>
          <span className="font-mono text-white/50">
            {idx + 1} / {frames.length} &nbsp;·&nbsp; Frame {current.frame}
          </span>
        </div>

        {/* Thumbnail strip */}
        {frames.length > 1 && (
          <div className="flex gap-2 justify-center flex-wrap">
            {frames.map((f, i) => (
              <button
                key={i}
                onClick={() => setIdx(i)}
                className={`w-16 h-10 rounded overflow-hidden border-2 transition-all focus-visible:outline-2
                            focus-visible:outline-white
                            ${i === idx ? "border-white opacity-100" : "border-transparent opacity-50 hover:opacity-75"}`}
                aria-label={`Jump to ${f.label}`}
                aria-pressed={i === idx}
              >
                <img src={f.url} alt={f.label} className="w-full h-full object-cover" />
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
