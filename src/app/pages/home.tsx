import { Link } from "react-router";
import { useRef, useEffect, useState } from "react";
import { Button } from "../components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "../components/ui/card";
import {
  Upload, Search, FileText, History, Shield, Zap, Eye,
  CheckCircle, ArrowRight, Activity,
} from "lucide-react";
import { useInView, useCountUp, usePrefersReducedMotion } from "../hooks/useAnimations";

// ── Static background glows (no blur-3xl, no float animation on mobile-first) ──
// Using radial-gradient layers with position:absolute — contained within the
// hero section. Max 3 layers, transform-only animation, 20-30s loops.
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
// 40ms stagger, 400ms per word, max total ~700ms. animation-fill-mode: both
// keeps words visible. prefers-reduced-motion → 0.01ms (theme.css).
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

// ── Count-up stat — above-fold, starts on mount (triggered=true always) ─────
function StatCard({ value, label, suffix = "" }: { value: number; label: string; suffix?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const count = useCountUp(value, 600, true); // above-fold: start immediately
  return (
    <div ref={ref} className="text-center min-w-0">
      <div className="text-4xl font-bold text-gradient-brand tabular-nums break-words">
        {count}{suffix}
      </div>
      <div className="text-sm text-muted-foreground mt-1 break-words">{label}</div>
    </div>
  );
}

// ── Feature card with scroll reveal ────────────────────────────────────────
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
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref);
  const reduced = usePrefersReducedMotion();

  return (
    <div
      ref={ref}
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
      <Card className="card-elevated group h-full border-border/60 bg-card/80 backdrop-blur-sm">
        <CardHeader>
          <div
            className="bg-gradient-brand p-3 rounded-xl w-fit mb-2 shadow-sm
                       group-hover:shadow-glow transition-all duration-250"
          >
            <Icon className="size-5 text-white" />
          </div>
          <CardTitle className="text-base font-semibold">{title}</CardTitle>
          <CardDescription className="text-sm leading-relaxed">{description}</CardDescription>
        </CardHeader>
      </Card>
    </div>
  );
}

// ── Step card ───────────────────────────────────────────────────────────────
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
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref);
  const reduced = usePrefersReducedMotion();

  return (
    <div
      ref={ref}
      className="text-center"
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
      <Card className="card-elevated border-border/60 bg-card/80 backdrop-blur-sm h-full">
        <CardHeader>
          <div
            className="text-5xl font-black text-gradient-brand mb-3 tabular-nums"
            aria-label={`Step ${step}`}
          >
            {step}
          </div>
          <CardTitle className="text-base font-semibold">{title}</CardTitle>
          <CardDescription className="text-sm leading-relaxed">{description}</CardDescription>
        </CardHeader>
      </Card>
    </div>
  );
}

// ── Main page ───────────────────────────────────────────────────────────────
const features = [
  { icon: Upload,   title: "Video Ingestion",        description: "Upload video files in multiple formats for temporal edit analysis" },
  { icon: Search,   title: "Feature Extraction",     description: "Extract optical flow, SSIM, pHash, and rolling median pairwise features" },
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
  { step: "01", title: "Upload Video",   description: "Select and upload your video file for analysis" },
  { step: "02", title: "AI Analysis",    description: "Our system extracts 27 temporal features and classifies boundaries" },
  { step: "03", title: "Get Report",     description: "Inspect before/junction/after frames and probability charts" },
];

export function HomePage() {
  const heroRef = useRef<HTMLDivElement>(null);
  const reduced = usePrefersReducedMotion();

  return (
    <div className="space-y-20">
      {/* ── Hero ────────────────────────────────────────────────── */}
      <section className="relative text-center space-y-8 py-16 px-4">
        <MeshBackground />

        <div className="relative z-10 space-y-6" ref={heroRef}>
          {/* Pill badge */}
          <div
            className="inline-flex items-center gap-2 bg-primary/10 text-primary
                       border border-primary/20 px-4 py-1.5 rounded-full text-sm font-medium
                       shadow-sm"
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
                       max-w-3xl mx-auto break-words hyphens-auto px-2"
          >
            <WordReveal text="Detect Video Cuts &" className="text-foreground" />{" "}
            <WordReveal text="Edits with Precision" className="text-gradient-brand" />
          </h1>

          {/* Subhead */}
          <p
            className="text-lg text-muted-foreground max-w-2xl mx-auto leading-relaxed"
            style={
              reduced
                ? {}
                : { animation: "slide-up-fade 400ms ease-out 300ms both" }
            }
          >
            Detect cuts, insertions, duplicated and dropped frames in videos using
            computer vision and temporal feature analysis.
          </p>

          {/* CTAs */}
          <div
            className="flex flex-wrap gap-4 justify-center pt-2"
            style={
              reduced
                ? {}
                : { animation: "slide-up-fade 400ms ease-out 400ms both" }
            }
          >
            <Button
              asChild
              size="lg"
              className="bg-gradient-brand hover:opacity-90 text-white shadow-md hover:shadow-glow
                         transition-all duration-250 active:scale-95 px-8 font-semibold"
            >
              <Link to="/upload">
                <Upload className="size-5 mr-2" />
                Start Analysis
              </Link>
            </Button>
            <Button
              asChild
              variant="outline"
              size="lg"
              className="border-border/70 hover:border-primary/40 hover:text-primary
                         hover:bg-primary/5 transition-all duration-150 active:scale-95 px-8"
            >
              <Link to="/history">
                <History className="size-5 mr-2" />
                View History
              </Link>
            </Button>
          </div>
        </div>
      </section>

      {/* ── Stats ───────────────────────────────────────────────── */}
      <section className="py-10">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-8 max-w-3xl mx-auto">
          <StatCard value={27}  label="Features per frame pair"  suffix="" />
          <StatCard value={2}   label="Detection stages"         suffix="" />
          <StatCard value={5}   label="Edit checks (cuts, insertions, duplications, dropped frames, periodic frame removal)" suffix="" />
          {/* Qualitative research prototype status card */}
          <div className="text-center min-w-0">
            <div className="text-2xl font-bold text-gradient-brand break-words">Experimental</div>
            <div className="text-sm text-muted-foreground mt-1 break-words">Research prototype</div>
          </div>
        </div>
      </section>

      {/* ── Features Grid ───────────────────────────────────────── */}
      <section className="space-y-8 content-visibility-auto">
        <div className="text-center space-y-2">
          <h2 className="text-3xl font-bold">Key Capabilities</h2>
          <p className="text-muted-foreground">Everything you need to detect video edits and inspect junction frames</p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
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

        <div className="relative z-10 max-w-3xl mx-auto text-center space-y-8 p-12">
          <h2 className="text-3xl font-bold text-white">Why Choose VideoGuard?</h2>

          <div className="grid sm:grid-cols-2 gap-4">
            {benefits.map((benefit, i) => (
              <div
                key={benefit}
                className="flex items-center gap-3 bg-white/15 backdrop-blur-sm rounded-xl p-4 text-left"
              >
                <CheckCircle className="size-5 text-white/80 flex-shrink-0" />
                <span className="font-medium text-white">{benefit}</span>
              </div>
            ))}
          </div>

          <Button
            asChild
            size="lg"
            className="bg-white text-primary hover:bg-white/90 shadow-lg
                       transition-all duration-150 active:scale-95 font-semibold px-8"
          >
            <Link to="/upload">
              Get Started Now
              <ArrowRight className="size-4 ml-2" />
            </Link>
          </Button>
        </div>
      </section>

      {/* ── How It Works ────────────────────────────────────────── */}
      <section className="space-y-8 content-visibility-auto">
        <div className="text-center space-y-2">
          <h2 className="text-3xl font-bold">How It Works</h2>
          <p className="text-muted-foreground">Three simple steps to detect video tampering</p>
        </div>

        <div className="grid md:grid-cols-3 gap-6">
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
