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
