# React Hooks Audit

Audit performed across every component in `src/app` (pages, sub-components, custom hooks, and UI primitives) to verify compliance with the Rules of Hooks:
1. No hook called after an early return or conditional render.
2. No hook called inside loops, conditions, callbacks, or `.map`.
3. All hooks declared unconditionally at the top of the component or custom hook.

## Audit Table

| Component / Hook | File | Hook Calls (Line Numbers) | Early Returns / Conditionals | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| `App` | `src/app/App.tsx` | L8: `useTheme` | None | PASS |
| `Layout` | `src/app/components/layout.tsx` | L15: `useLocation`<br>L16: `useState`<br>L17: `useState`<br>L18: `useState`<br>L19: `useRef`<br>L20: `useRef`<br>L23: `useEffect`<br>L30: `useEffect`<br>L38: `useEffect` | None | PASS |
| `ErrorBoundary` | `src/app/components/ErrorBoundary.tsx` | None (Class component) | L83: `if (this.state.error)` | PASS |
| `ErrorFallback` | `src/app/components/ErrorBoundary.tsx` | None (Stateless) | None | PASS |
| `FrameLightbox` | `src/app/components/FrameLightbox.tsx` | L18: `useState`<br>L19: `useRef`<br>L22: `useEffect`<br>L25: `useEffect` | L36: `if (!open \|\| frames.length === 0) return null` (occurs AFTER all hooks) | PASS |
| `CompareSlider` | `src/app/components/CompareSlider.tsx` | L22: `useState`<br>L23: `useRef`<br>L24: `useRef`<br>L28: `useCallback`<br>L34: `useCallback`<br>L40: `useCallback`<br>L45: `useEffect` | None | PASS |
| `ImageWithFallback` | `src/app/components/figma/ImageWithFallback.tsx` | L7: `useState` | None | PASS |
| `ThemeToggle` | `src/app/components/ui/theme-toggle.tsx` | L6: `useTheme` | None | PASS |
| `useInView` | `src/app/hooks/useAnimations.ts` | L10: `useState`<br>L12: `useEffect` | None before hooks (guard inside effect) | PASS |
| `useCountUp` | `src/app/hooks/useAnimations.ts` | L45: `useState`<br>L46: `useRef`<br>L48: `useEffect` | None before hooks (guard inside effect) | PASS |
| `usePrefersReducedMotion` | `src/app/hooks/useAnimations.ts` | L76: `useState`<br>L82: `useEffect` | None before hooks | PASS |
| `useTheme` | `src/app/hooks/useTheme.ts` | L20: `useState`<br>L28: `useEffect`<br>L33: `useEffect` | None before hooks | PASS |
| `MeshBackground` | `src/app/pages/home.tsx` | L13: `usePrefersReducedMotion` | None | PASS |
| `WordReveal` | `src/app/pages/home.tsx` | None (Pure CSS keyframes animation) | None | PASS |
| `StatCard` (Home) | `src/app/pages/home.tsx` | L72: `useRef`<br>L73: `useInView`<br>L74: `useCountUp` | None | PASS |
| `FeatureCard` | `src/app/pages/home.tsx` | L97: `useRef`<br>L98: `useInView`<br>L99: `usePrefersReducedMotion` | None | PASS |
| `StepCard` | `src/app/pages/home.tsx` | L142: `useRef`<br>L143: `useInView`<br>L144: `usePrefersReducedMotion` | None | PASS |
| `HomePage` | `src/app/pages/home.tsx` | L200: `useRef`<br>L201: `usePrefersReducedMotion` | None | PASS |
| `StepIndicator` | `src/app/pages/upload.tsx` | L60: `usePrefersReducedMotion` | None | PASS |
| `ProgressRing` | `src/app/pages/upload.tsx` | None (Stateless SVG) | None | PASS |
| `FileCard` | `src/app/pages/upload.tsx` | None (Stateless) | None | PASS |
| `UploadPage` | `src/app/pages/upload.tsx` | L162: `useNavigate`<br>L163: `useState`<br>L164: `useState`<br>L165: `useState`<br>L166: `useState`<br>L167: `useState`<br>L168: `useState`<br>L169: `useState`<br>L170: `useState`<br>L171: `useState`<br>L172: `useState`<br>L173: `useRef`<br>L175: `useEffect` | None before hooks | PASS |
| `Skeleton` | `src/app/pages/analysis.tsx` | None (Stateless) | None | PASS |
| `CardSkeleton` | `src/app/pages/analysis.tsx` | None (Stateless) | None | PASS |
| `CountUpNum` | `src/app/pages/analysis.tsx` | L44: `useRef`<br>L45: `useInView`<br>L46: `useCountUp` | None | PASS |
| `FrameImage` | `src/app/pages/analysis.tsx` | L54: `useState`<br>L55: `useEffect` | L57: `if (err \|\| !src) return ...` (occurs AFTER hooks) | PASS |
| `VideoTimeline` | `src/app/pages/analysis.tsx` | L88: `useState` | L90: `if (!duration \|\| duration <= 0) return null` (occurs AFTER hook) | PASS |
| `EditBadge` | `src/app/pages/analysis.tsx` | None (Stateless) | L191: conditional return | PASS |
| `VerdictBadge` | `src/app/pages/analysis.tsx` | None (Stateless) | L213: conditional return | PASS |
| `SummaryCard` | `src/app/pages/analysis.tsx` | None (Stateless) | None | PASS |
| `EventRow` | `src/app/pages/analysis.tsx` | L255: `useRef`<br>L256: `useInView` | None | PASS |
| `CadenceCard` | `src/app/pages/analysis.tsx` | None (Stateless) | None | PASS |
| `AnalysisPage` | `src/app/pages/analysis.tsx` | L388: `useParams`<br>L389: `useState` (data)<br>L390: `useState` (loading)<br>L391: `useState` (error)<br>L393: `useState` (pdfDownloading)<br>L395: `useState` (lightboxOpen)<br>L396: `useState` (lightboxFrames)<br>L397: `useState` (lightboxIdx)<br>L399: `useState` (compareEventIdx)<br>L401: `useEffect` | L411: `if (loading) return ...`<br>L429: `if (error \|\| !data \|\| !data.summary) return ...`<br>*(Fixed: `pdfDownloading` moved above early returns)* | PASS |
| `StatCard` (History) | `src/app/pages/history.tsx` | L28: `useRef`<br>L29: `useInView`<br>L30: `useCountUp` | None | PASS |
| `StatusBadge` | `src/app/pages/history.tsx` | None (Stateless) | L50-78: conditional returns | PASS |
| `HistoryItem` | `src/app/pages/history.tsx` | L92: `useRef`<br>L93: `useInView` | None | PASS |
| `HistoryPage` | `src/app/pages/history.tsx` | L219: `useState`<br>L220: `useState`<br>L221: `useState`<br>L222: `useState`<br>L223: `useState`<br>L224: `useState`<br>L226: `useEffect` | None | PASS |
| `TableCard` | `src/app/pages/database.tsx` | L99: `useRef`<br>L100: `useInView` | None | PASS |
| `DatabasePage` | `src/app/pages/database.tsx` | L161: `useState`<br>L162: `useState`<br>L163: `useState`<br>L165: `useEffect` | None | PASS |
| `NotFound` | `src/app/pages/not-found.tsx` | None (Stateless) | None | PASS |
| `PageSuspense` | `src/app/routes.tsx` | None (Stateless) | None | PASS |
| `Slider` | `src/app/components/ui/slider.tsx` | L16: `useMemo` | None | PASS |
| `InputOTP` | `src/app/components/ui/input-otp.tsx` | L46: `useContext` | None | PASS |
| `useChart` | `src/app/components/ui/chart.tsx` | L28: `useContext` | L49: `if (!context)` throws | PASS |
| `ChartContainer` | `src/app/components/ui/chart.tsx` | L49: `useId` | None | PASS |
| `ChartTooltipContent` | `src/app/components/ui/chart.tsx` | L129: `useChart`<br>L131: `useMemo` | L166: `if (!active \|\| !payload?.length) return null` (occurs AFTER hooks) | PASS |
| `ChartLegendContent` | `src/app/components/ui/chart.tsx` | L264: `useChart` | L271: `if (!payload?.length) return null` (occurs AFTER hook) | PASS |
| `Toaster` | `src/app/components/ui/sonner.tsx` | L7: `useTheme` | None | PASS |
| `useIsMobile` | `src/app/components/ui/use-mobile.ts` | L6: `useState`<br>L10: `useEffect` | None | PASS |
| `ToggleGroupItem` | `src/app/components/ui/toggle-group.tsx` | L51: `useContext` | None | PASS |
| `useSidebar` | `src/app/components/ui/sidebar.tsx` | L48: `useContext` | L49: `if (!context)` throws | PASS |
| `SidebarProvider` | `src/app/components/ui/sidebar.tsx` | L69: `useIsMobile`<br>L70: `useState`<br>L74: `useState`<br>L76: `useCallback`<br>L92: `useCallback`<br>L97: `useEffect` | None | PASS |
| `SidebarTrigger` | `src/app/components/ui/sidebar.tsx` | L261: `useSidebar` | None | PASS |
| `SidebarRail` | `src/app/components/ui/sidebar.tsx` | L283: `useSidebar` | None | PASS |
| `SidebarInset` | `src/app/components/ui/sidebar.tsx` | L512: `useSidebar` | None | PASS |
| `SidebarMenuSub` | `src/app/components/ui/sidebar.tsx` | L610: `useMemo` | None | PASS |
| `useFormField` | `src/app/components/ui/form.tsx` | L46: `useContext`<br>L47: `useContext`<br>L48: `useFormContext`<br>L49: `useFormState` | L51: throws if no fieldContext | PASS |
| `FormItem` | `src/app/components/ui/form.tsx` | L77: `useId` | None | PASS |
| `FormLabel` | `src/app/components/ui/form.tsx` | L94: `useFormField` | None | PASS |
| `FormControl` | `src/app/components/ui/form.tsx` | L109: `useFormField` | None | PASS |
| `FormDescription` | `src/app/components/ui/form.tsx` | L127: `useFormField` | None | PASS |
| `FormMessage` | `src/app/components/ui/form.tsx` | L140: `useFormField` | L143: `if (!body) return null` (occurs AFTER hook) | PASS |
| `useCarousel` | `src/app/components/ui/carousel.tsx` | L36: `useContext` | L37: throws if no context | PASS |
| `Carousel` | `src/app/components/ui/carousel.tsx` | L54: `useEmblaCarousel`<br>L61: `useState`<br>L62: `useState`<br>L64: `useCallback`<br>L70: `useCallback`<br>L74: `useCallback`<br>L78: `useCallback`<br>L91: `useEffect`<br>L96: `useEffect` | None | PASS |
| `CarouselContent` | `src/app/components/ui/carousel.tsx` | L136: `useCarousel` | None | PASS |
| `CarouselItem` | `src/app/components/ui/carousel.tsx` | L157: `useCarousel` | None | PASS |
| `CarouselPrevious` | `src/app/components/ui/carousel.tsx` | L180: `useCarousel` | None | PASS |
| `CarouselNext` | `src/app/components/ui/carousel.tsx` | L210: `useCarousel` | None | PASS |

## Identified & Resolved Violations

1. **Bug A (`AnalysisPage` in `src/app/pages/analysis.tsx`)**:
   - **Violation**: `const [pdfDownloading, setPdfDownloading] = useState(false)` was declared after early returns (`if (loading) return ...` and `if (error || !data || !data.summary) return ...`). When an analysis transitioned from loading to resolved, React encountered more hooks than during the initial render, causing: `"Rendered more hooks than during the previous render"`.
   - **Resolution**: Moved `pdfDownloading` and all newly added modal state hooks (`lightboxOpen`, `lightboxFrames`, `lightboxIdx`, `compareEventIdx`) to the top of `AnalysisPage` before any early returns.

2. **WordReveal in `src/app/pages/home.tsx`**:
   - **Violation**: Staggered word animation relied on runtime IntersectionObserver state and JS inline style transitions, causing unrevealed text if the observer didn't trigger in Safari.
   - **Resolution**: Converted to CSS keyframe animation (`@keyframes word-reveal` with `animation-fill-mode: both`), removing hook usage and guaranteeing render visibility.
