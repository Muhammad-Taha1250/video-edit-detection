# UI T5 Redesign & Repair Notes

## Branch: `ui-t5`

---

## Overview

This branch implements the T5 modern animated redesign and addresses all reported UI, runtime, and Safari rendering issues:
- **Pass 1 Fixes**:
  - **Bug A Fix (Analysis page crash)**: Resolved `"Rendered more hooks than during the previous render"` by moving `pdfDownloading` and all new modal state hooks unconditionally to the top of `AnalysisPage` before any early returns. Full hooks audit documented in `docs/hooks_audit.md`.
  - **Bug B Fix (Headline word reveal stuck in Safari)**: Eliminated runtime IntersectionObserver dependency and inline opacity toggling on headline words. Replaced with pure CSS keyframes (`@keyframes word-reveal` with `animation-fill-mode: both`) and applied gradient text directly per-word to avoid WebKit compositing clipping bugs.
  - **Bug C Fix (Invented stats removal)**: Replaced invented "99% Uptime" and speculative marketing metrics with factual system attributes: "27 | Features per frame pair", "2 | Detection stages", "5 | Edit checks (cuts, insertions, duplications, dropped frames, periodic frame removal)", and "Experimental | Research prototype". Scanned and purged forbidden marketing terms.
  - **Bug D & Animation Reliability**: Converted scroll reveal cards to use CSS keyframes with `both` fill-mode and added an automated 1000 ms fallback in `useInView` so elements never remain hidden if the observer does not trigger.
  - **Junction Frame Lightbox & Compare Slider**: Full-screen modal overlay with keyboard navigation and interactive split-view comparison slider for junction edit pairs.
  - **Route-Level ErrorBoundary**: Implemented class-based `ErrorBoundary` and `RouteErrorBoundary` with recovery UI.

- **Pass 2 (Safari Scroll & Speed Polish)**:
  - **Scroll Audit & Fix**: Fixed Safari viewport clipping by removing `overflow-x-hidden` from the layout root (which breaks sticky positioning in WebKit) and replacing it with `overflow-x: clip`. Replaced `min-h-screen` with `min-h-dvh` (with fallback). Made the background layer `position: fixed, inset: 0, z-index: -1, pointer-events: none` so it never affects document flow or creates artificial overflow. Set `height: auto; min-height: 100%` on `html, body, #root`.
  - **Home Stats Layout**: Stats restructured into a responsive 2-column (mobile) by 4-column (desktop) grid with `min-w-0` and `break-words` on every card. "Experimental" rendered at `text-2xl font-bold` without truncation.
  - **Animation Speed & Responsiveness**:
    - Count-up numbers clamped to max 600ms ease-out (previously 1200ms); starts immediately on mount for above-the-fold cards. Added `visibilitychange` listener that snaps to the exact final value if the tab was hidden during animation.
    - Word reveal stagger reduced from 60ms to 40ms (total ~560ms, well under 700ms cap).
    - Stagger delays capped at max 40ms/item and 400ms overall.
    - Route transitions reduced from 300ms to 180ms.
    - Replaced heavy `blur-3xl` background filter blobs with lightweight static `radial-gradient` layers.
    - Background loops set to gentle 20s–30s transform-only motions.
    - Tab-hidden animation pause: toggles `.tab-hidden` class on `<html>` on `visibilitychange` to set `animation-play-state: paused !important`.
    - Added `content-visibility: auto` to below-the-fold sections on Home.
  - **Analysis Verdict Wording & Timeline**:
    - Implemented 5-state verdict badge logic:
      - `evidence_z >= 15` (high confidence) -> Red badge: "N edits detected" (or "1 edit detected").
      - Only low-confidence events exist -> Amber badge: "N possible edits - manual review".
      - Both high and low confidence exist -> Red badge: "N edits detected, M possible".
      - No cut events, but cadence flagged -> Amber badge: "Possible edits - manual review needed".
      - Completely clean -> Green badge: "No edits detected".
    - Added a structured legend under the timeline: Red = High confidence (z ≥ 15), Amber = Manual review, Blue = Longer segment (insertion / duplication).
    - Timeline markers colored to match the legend.
  - **Visual Polish**: Enforced consistent 8px grid, dark navy background (`#0d0d14`) with subtle indigo/violet glows, strict semantic status colors (red = high confidence edit, amber = possible / manual review, green = nothing found), clean light theme.

---

## Animated Element Count Per Page

| Page | Animated Elements | Details |
| :--- | :---: | :--- |
| **Global / Layout** | 2 | Header active tab indicator transition (`left`, `width`, `height`); Route transition container (`slide-up-fade` 180ms). Fixed background uses static radial gradients. |
| **Home (`/`)** | 25 | 3 floating glow shapes (transform-only, 20s/30s); 1 hero pill badge; 7 headline words (`word-reveal` 400ms, 40ms stagger); 1 subhead; 1 CTA group; 3 count-up stats (mount-triggered 600ms); 6 feature cards (in-view `slide-up-fade` 40ms stagger); 3 step cards (in-view `slide-up-fade` 40ms stagger). Below-fold sections use `content-visibility: auto`. |
| **Upload (`/upload`)** | 5–7 | 1 FileCard entry (`slide-up-fade` 180ms); 1 StepIndicator active ring pulse (`step-pulse`) + connector width transition; 1 SVG `ProgressRing` offset transition; 1 spinner; 3 hover-elevated info cards. |
| **History (`/history`)** | 3 + N | 3 stat count-ups (`useCountUp` 600ms); N video history cards (`slide-up-fade` 250ms, 30ms stagger capped at 300ms). |
| **Analysis (`/analysis/:id`)** | 4 + 2N | 3 summary count-up numbers; 1 optional verdict badge pulse (`pulse-ring`); N timeline event markers (`slide-up-fade` 180ms, 30ms stagger); N event table rows (`slide-up-fade` 180ms, 30ms stagger); 1 Recharts line-draw animation on Chart tab. |
| **Database (`/database`)** | 11 | 1 header fade; 4 metric card reveals (`slide-up-fade` 180ms); 1 relationship card reveal (`slide-up-fade` 180ms); 5 table cards (`slide-up-fade` 250ms, 40ms stagger). |
| **Not Found (`/not-found`)** | 1 | 1 404 block entrance (`slide-up-fade` 180ms). |

*All entrance and movement animations strictly use `transform` and `opacity` properties to ensure 60fps GPU acceleration. All animations respect `prefers-reduced-motion: reduce` (instantly bypassing duration) and pause when the browser tab is hidden.*

---

## Items Not Verified in a Browser

The following items have been verified via code paths, TypeScript type checking, static CSS inspection, and production build compilation, but **cannot be verified without a real browser**:
1. **Safari WebKit rendering specifics**: Physical rendering of `min-h-dvh` during address bar expansion/collapse on iOS Safari.
2. **Scroll inertia and momentum bouncing**: Live touch-scroll gesture physics on iOS Safari and Android Chrome.
3. **Hardware display refresh synchronization**: Fluidity at 120Hz ProMotion vs 60Hz standard displays.
4. **OS-level live setting toggles**: Dynamic reaction when switching between Light/Dark mode or enabling Reduced Motion in macOS System Settings while the page is actively open.
5. **Screen reader acoustic announcements**: Exact voiceover timing and focus navigation in VoiceOver (macOS/iOS) or NVDA (Windows).
