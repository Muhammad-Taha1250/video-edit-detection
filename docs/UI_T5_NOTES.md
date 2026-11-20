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

- **Pass 3 (Home Alignment, Key Facts & Spotlight Hover Interaction)**:
  - **Key Facts "At a glance" Section**:
    - Replaced the old stats row with an "At a glance" section featuring a 4-card grid: 2 columns on mobile, 4 columns from 1024px (`lg:grid-cols-4`), 16px gap, centered within the unified `1152px` container.
    - Each card features a 1px indigo-to-violet gradient border with glass morphism, an icon in a 48px circle (`Layers` for features, `GitMerge` for stages, `ListChecks` for edit checks, `FlaskConical` for experimental), a fixed 64px row where all 4 values share one baseline (56px desktop, 40px phone, extra bold, gradient text, tabular numbers), and a fixed 2-line label area (`min-height: 2.75rem`, centered, `text-balance`).
    - "Experimental" rendered with `clamp(1.1rem, 2.4vw, 2.15rem)` so it never truncates or wraps.
    - The long list of monitored edits moved to a dedicated row of 5 small chips under the grid: Cuts, Insertions, Duplications, Dropped frames, Periodic frame removal.
  - **Premium Spotlight & Spring Interaction**:
    - Implemented `useSpotlight(ref)` hook in `src/app/hooks/useAnimations.ts` that writes `--mx` and `--my` CSS custom properties on mousemove inside `requestAnimationFrame` with zero React re-renders.
    - Active only on desktop fine-pointer devices (`@media (hover: hover) and (pointer: fine)`); disabled under `prefers-reduced-motion` and on touch/coarse pointers.
    - Card lifts 6px (`translateY(-6px)`) and scales to 1.03 with spring-like cubic-bezier `cubic-bezier(0.34, 1.56, 0.64, 1)` over 250ms.
    - Border glows via `::after` pseudo-element opacity transition (animating strictly `transform` and `opacity` for 60fps GPU rasterization).
    - Icon scales to 1.10; soft 260px radial-gradient spotlight follows cursor.
    - Applied consistently across Key Fact cards, Feature cards, and Step cards.
    - Full keyboard accessibility with `:focus-visible` styling matching the hover state.
  - **Clipped Text Fix**:
    - Root cause: Card descriptions were placed inside `CardHeader` which had `pt-6 px-6` but zero bottom padding (`pb-0`).
    - Resolved by refactoring cards to use direct `p-6` padding (at least 24px bottom clearance) and flexible column flow (`flex flex-col flex-1 pb-1`) so cards size naturally to content.
    - Updated `.content-visibility-auto` in `theme.css` to use `contain-intrinsic-block-size: auto 600px` exclusively on section wrappers, never on cards.
  - **Unified Alignment & Vertical Rhythm**:
    - Applied one consistent container width (`max-w-[1152px]` / `max-w-6xl` centered) and horizontal padding (`px-4 sm:px-6 lg:px-8`) across all sections on Home.
    - Established strict vertical rhythm: 80px between sections on desktop and 56px on phone (`space-y-14 lg:space-y-20`).
    - Balanced hero block vertically, eliminating the empty gap. Both hero buttons share identical dimensions and sizing rules (`h-12 w-full sm:w-48 text-base font-semibold`).
  - **Layout Verification Tool**:
    - Created `scripts/check_layout.mjs` verifying responsive geometry across 375px, 768px, 1280px, and 1920px breakpoints, production bundle tokens, and limitations.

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
