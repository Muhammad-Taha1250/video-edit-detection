import { useEffect, useState, useRef, RefObject } from "react";

/** Returns true once the element has entered the viewport (IntersectionObserver).
 *  Falls back to true after 1000ms if IO never fires (element already visible,
 *  or IO not supported). */
export function useInView(
  ref: RefObject<Element | null>,
  options: IntersectionObserverInit = { threshold: 0.1 }
): boolean {
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const el = ref.current;
    // If IO is unavailable or user prefers reduced motion, reveal immediately
    if (
      !el ||
      typeof IntersectionObserver === "undefined" ||
      (typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches)
    ) {
      setInView(true);
      return;
    }
    // Safety fallback: reveal after 1 s even if IO never fires
    const timer = setTimeout(() => setInView(true), 1000);
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        clearTimeout(timer);
        setInView(true);
        observer.disconnect();
      }
    }, options);
    observer.observe(el);
    return () => {
      observer.disconnect();
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return inView;
}

/** Counts up from 0 to target when triggered.
 *  Duration capped at 600ms (ease-out). Snaps to final value immediately
 *  if the tab was hidden during the animation. */
export function useCountUp(
  target: number,
  duration = 600,
  triggered = true
): number {
  const [value, setValue] = useState(0);
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    if (!triggered) return;
    // Respect reduced-motion → snap immediately
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) { setValue(target); return; }

    // Clamp duration to max 600ms
    const dur = Math.min(duration, 600);
    const start = performance.now();

    const animate = (now: number) => {
      const elapsed = now - start;
      const progress = Math.min(elapsed / dur, 1);
      // ease-out cubic
      const eased = 1 - Math.pow(1 - progress, 3);
      setValue(Math.round(eased * target));
      if (progress < 1) {
        rafRef.current = requestAnimationFrame(animate);
      } else {
        setValue(target); // guarantee exact final value
      }
    };
    rafRef.current = requestAnimationFrame(animate);

    // Snap to final value when tab returns from hidden
    const onVisibility = () => {
      if (!document.hidden) {
        if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
        setValue(target);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [target, duration, triggered]);

  return value;
}

/** Returns whether prefers-reduced-motion is set */
export function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() =>
    typeof window !== "undefined"
      ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
      : false
  );

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const handler = () => setReduced(mq.matches);
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, []);

  return reduced;
}

/**
 * Attaches cursor tracking to an element and updates --mx and --my CSS variables
 * via requestAnimationFrame without triggering React component re-renders.
 * Active exclusively on fine pointer devices (mouse/trackpad), disabled under
 * prefers-reduced-motion and on coarse pointer (touch).
 */
export function useSpotlight<T extends HTMLElement = HTMLDivElement>(
  ref: RefObject<T | null>
): void {
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof window === "undefined") return;

    // Disabled on touch/coarse pointers and under reduced motion
    const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!finePointer || reduced) return;

    let rafId: number | null = null;
    let pendingX = -9999;
    let pendingY = -9999;

    const updateCssVars = () => {
      if (el) {
        el.style.setProperty("--mx", `${pendingX}px`);
        el.style.setProperty("--my", `${pendingY}px`);
      }
      rafId = null;
    };

    const onMouseMove = (e: MouseEvent) => {
      const rect = el.getBoundingClientRect();
      pendingX = e.clientX - rect.left;
      pendingY = e.clientY - rect.top;

      if (rafId === null) {
        rafId = requestAnimationFrame(updateCssVars);
      }
    };

    const onMouseLeave = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      el.style.setProperty("--mx", "-9999px");
      el.style.setProperty("--my", "-9999px");
    };

    el.addEventListener("mousemove", onMouseMove, { passive: true });
    el.addEventListener("mouseleave", onMouseLeave, { passive: true });

    return () => {
      el.removeEventListener("mousemove", onMouseMove);
      el.removeEventListener("mouseleave", onMouseLeave);
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [ref]);
}
