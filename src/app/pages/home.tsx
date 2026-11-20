import { Link } from "react-router";
import { useRef } from "react";
import { Button } from "../components/ui/button";
import {
  Upload, Search, FileText, History, Shield, Eye,
  CheckCircle, ArrowRight, Activity, Zap,
  Layers, GitMerge, ListChecks, FlaskConical,
} from "lucide-react";
import {
  useInView,
  useCountUp,
  usePrefersReducedMotion,
  useSpotlight,
} from "../hooks/useAnimations";

// ── Static background glows (no blur-3xl, contained within hero) ───────────
function MeshBackground() {
  const reduced = usePrefersReducedMotion();
  return (
    <div className="absolute inset-0 pointer-events-none" aria-hidden="true">
      <div
        className={reduced ? "" : "animate-float-slow"}
        style={{
          position: "absolute", top: "-8rem", left: "-8rem",
          width: "36rem", height: "36rem", borderRadius: "50%",
          background: "radial-gradient(circle, rgba(99,102,241,0.18) 0%, transparent 70%)",
          animationDelay: "0s",
        }}
      />
      <div
        className={reduced ? "" : "animate-float-medium"}
        style={{
          position: "absolute", top: "25%", right: "-6rem",
          width: "28rem", height: "28rem", borderRadius: "50%",
          background: "radial-gradient(circle, rgba(139,92,246,0.14) 0%, transparent 70%)",
          animationDelay: "5s",
        }}
      />
      <div
        className={reduced ? "" : "animate-float-slow"}
        style={{
          position: "absolute", bottom: 0, left: "33%",
          width: "32rem", height: "32rem", borderRadius: "50%",
          background: "radial-gradient(circle, rgba(79,70,229,0.10) 0%, transparent 70%)",
          animationDelay: "12s",
        }}
      />
    </div>
  );
}

// ── Staggered word reveal ───────────────────────────────────────────────────
function WordReveal({ text, className = "" }: { text: string; className?: string }) {
  const words = text.split(" ");
  return (
    <span className={`inline ${className}`} aria-label={text}>
      {words.map((word, i) => (
        <span
          key={i}
          className={`inline-block mr-[0.3em] ${className}`}
          style={{
            animation: `word-reveal 400ms cubic-bezier(0.16,1,0.3,1) ${Math.min(i * 40, 400)}ms both`,
          }}
        >
          {word}
        </span>
      ))}
    </span>
  );
}

// ── Key fact card with spotlight & spring hover effect ──────────────────────
function KeyFactCard({
  icon: Icon,
  value,
  label,
  isText = false,
  delay = 0,
}: {
  icon: React.ComponentType<{ className?: string }>;
  value: number | string;
  label: string;
  isText?: boolean;
  delay?: number;
}) {
  const cardRef = useRef<HTMLDivElement>(null);
  useSpotlight(cardRef);
  const inView = useInView(cardRef);
  const reduced = usePrefersReducedMotion();
  const numericVal = typeof value === "number" ? value : 0;
  const count = useCountUp(numericVal, 600, true);

  return (
    <div
      ref={cardRef}
      tabIndex={0}
      role="region"
      aria-label={`${value} ${label}`}
      className="card-spotlight card-fact-glass card-elevated h-full rounded-2xl p-6 flex flex-col items-center
                 text-center justify-between focus-visible:outline-none"
      style={
        reduced
          ? {}
          : inView
          ? {
              animation: `slide-up-fade 400ms cubic-bezier(0.16,1,0.3,1) ${Math.min(delay, 400)}ms both`,
            }
          : {}
      }
    >
      <div className="card-spotlight-overlay" aria-hidden="true" />
      <div className="relative z-10 flex flex-col items-center w-full h-full justify-between">
        {/* 48px circle icon */}
        <div className="card-spotlight-icon size-12 rounded-full bg-primary/10 dark:bg-primary/15 border border-primary/20 flex items-center justify-center text-primary mb-3 shadow-xs">
          <Icon className="size-6 text-primary" />
        </div>

        {/* 64px fixed tall row sharing one baseline */}
        <div className="h-16 w-full flex items-end justify-center pb-1.5">
          {isText ? (
            <span className="text-[clamp(1.1rem,2.4vw,2.15rem)] font-black leading-none text-gradient-brand tracking-tight whitespace-nowrap">
              {value}
            </span>
          ) : (
            <span className="text-[40px] lg:text-[56px] font-black leading-none text-gradient-brand tabular-nums tracking-tight">
              {count}
            </span>
          )}
        </div>

        {/* Fixed two-line label area */}
        <div className="min-h-[2.75rem] w-full flex items-center justify-center mt-2 px-1">
          <p className="text-sm font-medium text-muted-foreground text-center text-balance leading-snug">
            {label}
          </p>
        </div>
      </div>
    </div>
  );
}

// ── Feature card with spotlight & spring hover effect ───────────────────────
function FeatureCard({
  icon: Icon,
  title,
  description,
  delay = 0,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  description: string;
  delay?: number;
}) {
  const cardRef = useRef<HTMLDivElement>(null);
  useSpotlight(cardRef);
  const inView = useInView(cardRef);
  const reduced = usePrefersReducedMotion();

  return (
    <div
      ref={cardRef}
      tabIndex={0}
      className="card-spotlight card-elevated h-full border border-border/60 bg-card/80 backdrop-blur-sm
                 rounded-2xl p-6 flex flex-col focus-visible:outline-none"
      style={
        reduced
          ? {}
          : inView
          ? {
              animation: `slide-up-fade 400ms cubic-bezier(0.16,1,0.3,1) ${Math.min(delay, 400)}ms both`,
            }
          : {}
      }
    >
      <div className="card-spotlight-overlay" aria-hidden="true" />
      <div className="relative z-10 flex flex-col flex-1 pb-1">
        <div className="card-spotlight-icon bg-gradient-brand p-3 rounded-xl w-fit mb-4 shadow-sm">
          <Icon className="size-5 text-white" />
        </div>
        <h3 className="text-base font-semibold mb-2">{title}</h3>
        <p className="text-sm text-muted-foreground leading-relaxed flex-1">{description}</p>
      </div>
    </div>
  );
}

// ── Step card with spotlight & spring hover effect ──────────────────────────
function StepCard({
  step,
  title,
  description,
  delay = 0,
}: {
  step: string;
  title: string;
  description: string;
  delay?: number;
}) {
  const cardRef = useRef<HTMLDivElement>(null);
  useSpotlight(cardRef);
  const inView = useInView(cardRef);
  const reduced = usePrefersReducedMotion();

  return (
    <div
      ref={cardRef}
      tabIndex={0}
      className="card-spotlight card-elevated h-full border border-border/60 bg-card/80 backdrop-blur-sm
                 rounded-2xl p-6 flex flex-col text-center focus-visible:outline-none"
      style={
        reduced
          ? {}
          : inView
          ? {
              animation: `slide-up-fade 400ms cubic-bezier(0.16,1,0.3,1) ${Math.min(delay, 400)}ms both`,
            }
          : {}
      }
    >
      <div className="card-spotlight-overlay" aria-hidden="true" />
      <div className="relative z-10 flex flex-col flex-1 pb-1">
        <div
          className="card-spotlight-icon text-5xl font-black text-gradient-brand mb-3 tabular-nums"
          aria-label={`Step ${step}`}
        >
          {step}
        </div>
        <h3 className="text-base font-semibold mb-2">{title}</h3>
        <p className="text-sm text-muted-foreground leading-relaxed flex-1">{description}</p>
      </div>
    </div>
  );
}

// ── Factual data lists ──────────────────────────────────────────────────────
const features = [
  { icon: Upload,   title: "Video Ingestion",         description: "Upload video files in multiple formats for temporal edit analysis" },
  { icon: Search,   title: "Feature Extraction",      description: "Extract optical flow, SSIM, pHash, and rolling median pairwise features" },
  { icon: Shield,   title: "Edit Boundary Detection", description: "Identify physical cut boundaries, insertions, and duplication junctions" },
  { icon: Eye,      title: "Junction Frame Viewer",   description: "Inspect before, junction, and after frames side-by-side with exact timestamps" },
  { icon: FileText, title: "Detailed Reports",        description: "Review detected events, duration, cut probabilities, and export findings" },
  { icon: History,  title: "Analysis History",        description: "Access and review all previous video analyses and saved frames" },
];

const benefits = [
  "Two-Stage Detection Model",
  "Junction Frame Extraction",
  "Self-Similarity Lag Analysis",
  "Clean Web Dashboard",
];

const steps = [
  { step: "01", title: "Upload Video", description: "Select and upload your video file for analysis" },
  { step: "02", title: "AI Analysis",  description: "Our system extracts 27 temporal features and classifies boundaries" },
  { step: "03", title: "Get Report",   description: "Inspect before/junction/after frames and probability charts" },
];

const editCheckChips = [
  "Cuts",
  "Insertions",
  "Duplications",
  "Dropped frames",
  "Periodic frame removal",
];

export function HomePage() {
  const heroRef = useRef<HTMLDivElement>(null);
  const reduced = usePrefersReducedMotion();

  return (
    <div className="w-full max-w-[1152px] mx-auto px-4 sm:px-6 lg:px-8 space-y-14 lg:space-y-20">
      {/* ── Hero ────────────────────────────────────────────────── */}
      <section className="relative text-center py-6 sm:py-8 lg:py-10">
        <MeshBackground />

        <div className="relative z-10 max-w-3xl mx-auto space-y-6" ref={heroRef}>
          {/* Pill badge */}
          <div
            className="inline-flex items-center gap-2 bg-primary/10 text-primary
                       border border-primary/20 px-4 py-1.5 rounded-full text-sm font-medium
                       shadow-xs"
            style={
              reduced
                ? {}
                : { animation: "slide-up-fade 400ms ease-out both" }
            }
          >
            <Zap className="size-4" />
            Video Edit Detection System — Experimental
          </div>

          {/* Headline */}
          <h1
            className="text-4xl sm:text-5xl lg:text-6xl font-black tracking-tight leading-tight
                       break-words hyphens-auto px-2"
          >
            <WordReveal text="Detect Video Cuts &" className="text-foreground" />{" "}
            <WordReveal text="Edits with Precision" className="text-gradient-brand" />
          </h1>

          {/* Subhead */}
          <p
            className="text-lg text-muted-foreground leading-relaxed"
            style={
              reduced
                ? {}
                : { animation: "slide-up-fade 400ms ease-out 300ms both" }
            }
          >
            Detect cuts, insertions, duplicated and dropped frames in videos using
            computer vision and temporal feature analysis.
          </p>

          {/* Balanced CTAs with identical height and width rules */}
          <div
            className="flex flex-col sm:flex-row items-center justify-center gap-4 pt-2"
            style={
              reduced
                ? {}
                : { animation: "slide-up-fade 400ms ease-out 400ms both" }
            }
          >
            <Button
              asChild
              size="lg"
              className="h-12 w-full sm:w-48 bg-gradient-brand hover:opacity-90 text-white shadow-md hover:shadow-glow
                         transition-all duration-250 active:scale-95 font-semibold text-base"
            >
              <Link to="/upload" className="flex items-center justify-center">
                <Upload className="size-5 mr-2 shrink-0" />
                Start Analysis
              </Link>
            </Button>
            <Button
              asChild
              variant="outline"
              size="lg"
              className="h-12 w-full sm:w-48 border-border/70 hover:border-primary/40 hover:text-primary
                         hover:bg-primary/5 transition-all duration-150 active:scale-95 text-base font-semibold"
            >
              <Link to="/history" className="flex items-center justify-center">
                <History className="size-5 mr-2 shrink-0" />
                View History
              </Link>
            </Button>
          </div>
        </div>
      </section>

      {/* ── Key Facts: At a glance ──────────────────────────────── */}
      <section className="space-y-6">
        <div className="text-center space-y-1.5">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">At a glance</h2>
          <p className="text-muted-foreground text-sm sm:text-base">Core architecture and detection capabilities</p>
        </div>

        {/* 4 Equal-height cards (2 cols phone, 4 cols from 1024px, 16px gap) */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 items-stretch">
          <KeyFactCard
            icon={Layers}
            value={27}
            label="Features per frame pair"
            delay={0}
          />
          <KeyFactCard
            icon={GitMerge}
            value={2}
            label="Detection stages"
            delay={60}
          />
          <KeyFactCard
            icon={ListChecks}
            value={5}
            label="Edit checks"
            delay={120}
          />
          <KeyFactCard
            icon={FlaskConical}
            value="Experimental"
            label="Research prototype"
            isText
            delay={180}
          />
        </div>

        {/* Five small chips under the grid */}
        <div className="flex flex-wrap items-center justify-center gap-2 pt-2">
          <span className="text-xs font-medium text-muted-foreground mr-1">Monitored edits:</span>
          {editCheckChips.map((chip) => (
            <span
              key={chip}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium
                         bg-muted/60 dark:bg-muted/40 border border-border/70 text-foreground/85
                         shadow-xs transition-colors hover:border-primary/40 hover:text-primary"
            >
              <span className="size-1.5 rounded-full bg-brand-500 shrink-0" aria-hidden="true" />
              {chip}
            </span>
          ))}
        </div>
      </section>

      {/* ── Features Grid ───────────────────────────────────────── */}
      <section className="space-y-6 content-visibility-auto">
        <div className="text-center space-y-1.5">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">Key Capabilities</h2>
          <p className="text-muted-foreground text-sm sm:text-base">Everything you need to detect video edits and inspect junction frames</p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5 items-stretch">
          {features.map((feature, i) => (
            <FeatureCard key={feature.title} {...feature} delay={Math.min(i * 40, 400)} />
          ))}
        </div>
      </section>

      {/* ── Benefits banner ─────────────────────────────────────── */}
      <section className="relative overflow-hidden rounded-2xl content-visibility-auto">
        {/* Gradient background */}
        <div className="absolute inset-0 bg-gradient-brand opacity-95" aria-hidden="true" />
        {/* Mesh over gradient */}
        <div
          className="absolute inset-0 opacity-20"
          style={{
            backgroundImage: "radial-gradient(circle at 20% 50%, white 0%, transparent 50%), radial-gradient(circle at 80% 20%, white 0%, transparent 50%)",
          }}
          aria-hidden="true"
        />

        <div className="relative z-10 max-w-3xl mx-auto text-center space-y-8 p-8 sm:p-12">
          <h2 className="text-2xl sm:text-3xl font-bold text-white tracking-tight">Why Choose VideoGuard?</h2>

          <div className="grid sm:grid-cols-2 gap-4">
            {benefits.map((benefit) => (
              <div
                key={benefit}
                className="flex items-center gap-3 bg-white/15 backdrop-blur-sm rounded-xl p-4 text-left"
              >
                <CheckCircle className="size-5 text-white/90 flex-shrink-0" />
                <span className="font-medium text-white">{benefit}</span>
              </div>
            ))}
          </div>

          <Button
            asChild
            size="lg"
            className="h-12 bg-white text-primary hover:bg-white/90 shadow-lg
                       transition-all duration-150 active:scale-95 font-semibold px-8 text-base"
          >
            <Link to="/upload" className="flex items-center justify-center">
              Get Started Now
              <ArrowRight className="size-4 ml-2" />
            </Link>
          </Button>
        </div>
      </section>

      {/* ── How It Works ────────────────────────────────────────── */}
      <section className="space-y-6 content-visibility-auto">
        <div className="text-center space-y-1.5">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">How It Works</h2>
          <p className="text-muted-foreground text-sm sm:text-base">Three simple steps to detect video tampering</p>
        </div>

        <div className="grid md:grid-cols-3 gap-6 items-stretch">
          {steps.map((s, i) => (
            <StepCard key={s.step} {...s} delay={Math.min(i * 40, 400)} />
          ))}
        </div>
      </section>

      {/* ── Disclaimer ──────────────────────────────────────────── */}
      <section className="content-visibility-auto">
        <div
          className="flex items-start gap-3 bg-amber-50 dark:bg-amber-950/30
                     border border-amber-200 dark:border-amber-800/50 rounded-xl p-4 text-sm
                     text-amber-800 dark:text-amber-200"
        >
          <Activity className="size-5 text-amber-600 dark:text-amber-400 flex-shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-semibold">Experimental System</p>
            <p className="text-amber-700 dark:text-amber-300 leading-relaxed">
              VideoGuard is an experimental detection system. Not detecting an edit does not guarantee
              the video is authentic. Low-confidence events require manual review. Cadence detection
              is tested on 50 short clips (10 positives) and may flag videos with natural periodic motion.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
