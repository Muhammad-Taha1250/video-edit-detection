# UI T5 Redesign & Repair Notes

## Branch: `ui-t5`

---

## Overview

This branch implements the T5 modern animated redesign and addresses all reported UI and runtime issues:
- **Bug A Fix (Analysis page crash)**: Resolved `"Rendered more hooks than during the previous render"` by moving `pdfDownloading` and all new modal state hooks unconditionally to the top of `AnalysisPage` before any early returns. Full hooks audit documented in `docs/hooks_audit.md`.
- **Bug B Fix (Headline word reveal stuck in Safari)**: Eliminated runtime IntersectionObserver dependency and inline opacity toggling on headline words. Replaced with pure CSS keyframes (`@keyframes word-reveal` with `animation-fill-mode: both`) and applied gradient text directly per-word to avoid WebKit compositing clipping bugs.
- **Bug C Fix (Invented stats removal)**: Replaced invented "99% Uptime" and speculative marketing metrics with factual system attributes: "27 | Features per frame pair", "2 | Detection stages", "5 | Edit checks (cuts, insertions, duplications, dropped frames, periodic frame removal)", and "Experimental | Research prototype". Scanned and purged forbidden marketing terms ("forensic-grade", "advanced forensics", "accurate", "accuracy", "instant").
- **Bug D & Animation Reliability**: Converted scroll reveal cards to use CSS keyframes with `both` fill-mode and added an automated 1000 ms fallback in `useInView` so elements never remain hidden if the observer does not trigger.
- **New Feature: Junction Frame Lightbox**: Full-screen modal overlay with keyboard navigation (`Esc` closes, `ArrowLeft` / `ArrowRight` cycles through frames) and focus trapping.
- **New Feature: Before/After Comparison Slider**: Interactive split-view comparison slider for junction edit pairs in the Frames tab.
- **Route-Level ErrorBoundary**: Implemented class-based `ErrorBoundary` and `RouteErrorBoundary` with user-friendly error fallback card, hard reload, back to home, collapsible error details, and guaranteed `console.error` reporting.

---

## Changed Files

### New Files
| File | Purpose |
| :--- | :--- |
| `docs/hooks_audit.md` | Comprehensive React Hooks audit across all components and hooks in `src/app` |
| `scripts/check_contrast.mjs` | Node script calculating WCAG AA relative luminance contrast ratios from CSS tokens |
| `scripts/smoke_test.mjs` | Node smoke test validating production routes (`/`, `/upload`, `/analysis/1`, `/history`, `/database`), assets, and 404 responses |
| `src/app/components/ErrorBoundary.tsx` | Route-level class error boundary with friendly recovery UI and collapsible stack trace |
| `src/app/components/FrameLightbox.tsx` | Modal lightbox viewer for junction frames with Esc/Arrow keys and thumbnail strip |
| `src/app/components/CompareSlider.tsx` | Interactive before/after split slider for comparing pre- and post-cut frames |
| `src/app/components/ui/theme-toggle.tsx` | Sun/Moon theme toggle button component |
| `src/app/hooks/useAnimations.ts` | `useInView` (with 1000ms fallback & reduced-motion bypass), `useCountUp`, `usePrefersReducedMotion` |
| `src/app/hooks/useTheme.ts` | Theme provider hook with system preference detection and `localStorage` persistence |

### Modified Files
| File | What Changed |
| :--- | :--- |
| `src/styles/theme.css` | Design token system (colors, gradients, shadows, radius, motion). Adjusted dark & light `--success`, `--warning`, and `--destructive` to meet WCAG AA contrast (≥4.5:1). Enhanced input borders. Added `@keyframes word-reveal`. |
| `src/app/App.tsx` | Theme initialization; `<Toaster richColors position="bottom-right" closeButton />`. |
| `src/app/routes.tsx` | Lazy code-splitting with `Suspense` and `ErrorBoundary` on each route; added `RouteErrorBoundary` as root `errorElement`. |
| `src/app/components/layout.tsx` | Sticky glass header with shrink-on-scroll; sliding active tab pill indicator; route transitions; theme toggle; added `overflow-x-hidden`. |
| `src/app/pages/home.tsx` | Mesh background; CSS-based `WordReveal`; accurate stats cards; non-hiding `FeatureCard` and `StepCard`; responsive 375px headline wrap. |
| `src/app/pages/upload.tsx` | Accessible SVG `ProgressRing`; animated `StepIndicator`; enhanced drag-and-drop feedback; preserves all API metadata fields. |
| `src/app/pages/analysis.tsx` | Fixed Bug A hook ordering; integrated `FrameLightbox` and `CompareSlider` into Saved Frame Evidence tab; preserved timeline, cadence card, and disclaimers. |
| `src/app/pages/history.tsx` | Memoized animated list items with CSS keyframe reveals; preserved delete dialog, search, and status filter. |
| `src/app/pages/database.tsx` | Scroll-animated schema table cards; preserved relational mappings and schema definitions. |
| `src/app/pages/not-found.tsx` | Clean 404 presentation with gradient typography. |
| `src/app/components/ui/sonner.tsx` | Connected to internal `useTheme()` for accurate dark/light styling. |

---

## Verification & Automated Test Results

### 1. Production Build (`npm run build`)
- **Status**: PASSED (0 errors, 0 warnings)
- **Output Chunks**:
  - `dist/index.html`: `0.81 kB` (gzip: `0.46 kB`)
  - `dist/assets/index-D2Hxgouu.css`: `130.55 kB` (gzip: `20.77 kB`)
  - `dist/assets/index-BpgIvIMn.js` (core vendor): `311.36 kB` (gzip: `99.40 kB`)
  - `dist/assets/home-DPhVCmep.js`: `10.69 kB` (gzip: `3.47 kB`)
  - `dist/assets/upload-ropnpaYW.js`: `14.92 kB` (gzip: `5.16 kB`)
  - `dist/assets/history-CBGF_lHK.js`: `91.28 kB` (gzip: `30.26 kB`)
  - `dist/assets/database-Df1yZfe8.js`: `11.14 kB` (gzip: `3.67 kB`)
  - `dist/assets/analysis-B28CnyYs.js`: `440.71 kB` (gzip: `121.41 kB`, includes recharts & lightbox)

### 2. WCAG Contrast Check (`node scripts/check_contrast.mjs`)
- **Status**: PASSED
- **Key Pairs**:
  - `foreground on background` (Light: `18.05:1`, Dark: `16.62:1`) — PASS AA
  - `muted-foreground on background` (Light: `4.91:1`, Dark: `6.81:1`) — PASS AA
  - `muted-foreground on card` (Light: `5.20:1`, Dark: `6.33:1`) — PASS AA
  - `primary-foreground on primary` (Light: `6.29:1`, Dark: `6.49:1`) — PASS AA
  - `white on destructive` (Light: `4.83:1`, Dark: `4.83:1`) — PASS AA
  - `white on success` (Light: `5.02:1`, Dark: `5.02:1`) — PASS AA
  - `white on warning` (Light: `5.02:1`, Dark: `5.02:1`) — PASS AA
  - `foreground on input-background` (Light: `16.89:1`, Dark: `14.15:1`) — PASS AA
  - `white on brand-500` (Light: `4.47:1`, Dark: `4.47:1`) — PASS AA-Large (≥3:1)

### 3. Node Production Smoke Test (`node scripts/smoke_test.mjs`)
- **Status**: PASSED (26 passed, 0 failed)
- Verified root `/`, client routes `/upload`, `/analysis/1`, `/history`, `/database`, all 19 JavaScript/CSS assets, and 404 handling.

### 4. React Hooks Audit (`docs/hooks_audit.md`)
- **Status**: PASSED (67 components and hooks audited, 0 violations remaining).

---

## Items Not Verified in a Browser

Per instructions, the following items have been verified via code inspection, TypeScript compilation, build analysis, and Node test scripts, but **have not been run in a live browser**:
- Live visual rendering and cross-browser visual fidelity (Safari, Chrome, Firefox).
- Drag-and-drop file upload interaction in a live DOM session.
- Real-time video playback and canvas/frame rendering with running backend microservices.
- Visual appearance of before/after split slider under touch gestures on mobile devices.
- Screen reader announcements in VoiceOver / NVDA.
