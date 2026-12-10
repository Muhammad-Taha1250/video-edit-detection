import { useState, useEffect, useRef, lazy, Suspense, memo } from "react";
import { useParams, Link } from "react-router";
import { Button } from "../components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "../components/ui/card";
import { Badge } from "../components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../components/ui/tabs";
import { Separator } from "../components/ui/separator";
import {
  Download, AlertTriangle, CheckCircle, FileVideo, Film, Activity, ArrowLeft,
  Loader2, Clock, Layers, Sparkles, Info, Scissors, RefreshCw, FileText,
  Maximize2, SplitSquareHorizontal,
} from "lucide-react";
import { toast } from "sonner";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip,
  Legend, ResponsiveContainer, ReferenceLine,
} from "recharts";
import {
  getResults,
  getFrameUrl,
  getReportPdfUrl,
  getHealth,
  API_BASE,
  type AnalysisResultsResponse,
  type EditEvent,
} from "../lib/api";
import { useInView, useCountUp } from "../hooks/useAnimations";
import { FrameLightbox, type LightboxFrame } from "../components/FrameLightbox";
import { CompareSlider } from "../components/CompareSlider";

// ── Skeleton component ─────────────────────────────────────────────────────
function Skeleton({ className = "" }: { className?: string }) {
  return (
    <div className={`rounded-lg skeleton-shimmer ${className}`} aria-hidden="true" />
  );
}

function CardSkeleton() {
  return (
    <Card className="border-border/50">
      <CardHeader className="pb-2">
        <Skeleton className="h-3 w-24" />
      </CardHeader>
      <CardContent>
        <Skeleton className="h-7 w-16" />
      </CardContent>
    </Card>
  );
}

// ── Count-up number ──────────────────────────────────────────────────────────
function CountUpNum({ value, suffix = "", className = "" }: {
  value: number; suffix?: string; className?: string;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref);
  const count = useCountUp(value, 600, inView);
  return <span ref={ref} className={className}>{count}{suffix}</span>;
}

// ── Frame image with lazy load & fallback ────────────────────────────────────
const FrameImage = memo(function FrameImage({
  src, alt, className = "w-full h-full object-contain",
}: { src: string; alt: string; className?: string }) {
  const [err, setErr] = useState(false);
  useEffect(() => { setErr(false); }, [src]);

  if (err || !src) {
    return (
      <div className="w-full h-full min-h-[140px] flex flex-col items-center justify-center
                      p-3 text-center bg-slate-900 border border-slate-800 text-slate-300">
        <AlertTriangle className="size-5 text-amber-500 mb-1.5 shrink-0" />
        <span className="text-xs font-semibold text-slate-200">Frame unavailable</span>
        <span className="text-[10px] text-slate-400 font-mono mt-1 break-all px-2 select-all line-clamp-3"
          title={src}>{src || "No URL provided"}</span>
      </div>
    );
  }
  return (
    <img src={src} alt={alt} className={className}
      loading="lazy" onError={() => setErr(true)} />
  );
});

// Wording shared with the PDF report (server/pdfReport.js)
export const NO_EDITS_TEXT =
  "No edits detected at the current sensitivity. This check cannot rule out subtle edits.";

// ── Helper functions ──────────────────────────────────────────────────────────
// Confidence = Stage 2 class probability. Low whenever confidence < 50% (no legacy z-score rule).
function isEventLowConfidence(ev?: { confidence?: number; evidence_z?: number | null } | number): boolean {
  if (ev === undefined || ev === null) return false;
  let conf = typeof ev === "object" ? (typeof ev.confidence === "number" ? ev.confidence : 1.0) : ev;
  if (conf > 1.0) conf = conf / 100.0;
  return conf < 0.5;
}

function computeClientReliability(type?: string, confidence?: number): "high" | "medium" | "low" {
  let conf = typeof confidence === "number" ? confidence : 1.0;
  if (conf > 1.0) conf = conf / 100.0;
  if (conf < 0.5) return "low";
  switch ((type || "").toLowerCase()) {
    case "scene_cut":
    case "insertion":
    case "authentic":
      return "high";
    case "duplication":
      return "medium";
    default:
      return "low";
  }
}

function isEventHighConfidence(ev?: EditEvent): boolean {
  if (!ev) return false;
  return (ev.reliability ?? computeClientReliability(ev.edit_type, ev.confidence)) === "high";
}

function getTimelineColor(ev: EditEvent): string {
  const type = ev.edit_type?.toLowerCase();
  if (type === "insertion" || type === "duplication") {
    return "#3b82f6"; // blue: longer segment
  }
  if (isEventHighConfidence(ev)) {
    return "#ef4444"; // red: high confidence
  }
  return "#f59e0b"; // amber: manual review
}

// ── Timeline bar ─────────────────────────────────────────────────────────────
function VideoTimeline({ duration, events }: { duration: number; events: EditEvent[] }) {
  // Hook must be unconditional — declare before any early return
  const [tooltip, setTooltip] = useState<{ ev: EditEvent; x: number } | null>(null);
  // After all hooks, guard is safe
  if (!duration || duration <= 0) return null;

  return (
    <div className="space-y-2">
      <p className="text-xs text-muted-foreground font-medium">Video Timeline</p>
      <div className="relative h-8 bg-muted/60 rounded-lg overflow-visible group">
        {/* Background bar */}
        <div className="absolute inset-0 rounded-lg bg-gradient-to-r from-muted/80 to-muted/40" />

        {/* Event markers */}
        {events.map((ev, i) => {
          const left  = (ev.start_time / duration) * 100;
          const width = Math.max(((ev.end_time - ev.start_time) / duration) * 100, 0.5);
          const col   = getTimelineColor(ev);

          return (
            <div
              key={i}
              className="absolute top-1 bottom-1 rounded cursor-pointer opacity-80 hover:opacity-100
                         transition-all duration-150 hover:scale-y-110"
              style={{
                left: `${left}%`, width: `${width}%`,
                background: col,
                minWidth: 4,
                animation: `slide-up-fade 180ms ease-out ${Math.min(i * 30, 300)}ms both`,
              }}
              onMouseEnter={e => setTooltip({ ev, x: e.clientX })}
              onMouseLeave={() => setTooltip(null)}
              role="presentation"
            />
          );
        })}

        {/* Tooltip */}
        {tooltip && (
          <div
            className="fixed z-50 bottom-full mb-2 px-3 py-2 bg-popover border border-border
                       rounded-lg shadow-lg text-xs whitespace-nowrap pointer-events-none"
            style={{ left: `${tooltip.x}px`, transform: "translateX(-50%)" }}
          >
            <div className="font-semibold capitalize">{tooltip.ev.edit_type?.replace("_", " ")}</div>
            <div className="text-muted-foreground">
              {tooltip.ev.start_time.toFixed(2)}s – {tooltip.ev.end_time.toFixed(2)}s
            </div>
          </div>
        )}
      </div>
      {/* Time labels */}
      <div className="flex justify-between text-[10px] text-muted-foreground">
        <span>0s</span>
        <span>{(duration / 2).toFixed(1)}s</span>
        <span>{duration}s</span>
      </div>
      {/* Legend */}
      <div className="flex flex-wrap items-center gap-4 pt-2 text-xs text-muted-foreground border-t border-border/40 mt-3">
        <span className="font-medium text-foreground text-[11px]">Legend:</span>
        <div className="flex items-center gap-1.5">
          <span className="size-2.5 rounded-sm bg-red-500 inline-block shrink-0" />
          <span>High reliability</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="size-2.5 rounded-sm bg-amber-500 inline-block shrink-0" />
          <span>Manual review</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="size-2.5 rounded-sm bg-blue-500 inline-block shrink-0" />
          <span>Longer segment (insertion / duplication)</span>
        </div>
      </div>
    </div>
  );
}

function getFriendlyName(type?: string): string {
  if (!type) return "Edit";
  switch (type.toLowerCase()) {
    case "scene_cut":   return "Scene cut / splice";
    case "deletion":    return "Deletion (same-scene cut)";
    case "insertion":   return "Segment insertion";
    case "duplication": return "Frame duplication";
    case "frame_drop":
    case "framedrop":   return "Dropped frames";
    case "possible_edit": return "Possible edit (type uncertain)";
    default:            return type;
  }
}

function formatRoleLabel(role: string): string {
  const map: Record<string, string> = {
    before:       "Before Cut (Pre-edit)",
    junction:     "Junction Frame (First Post-cut)",
    after:        "After Cut (Post-edit)",
    before_start: "Before Start (Pre-edit)",
    start:        "Start Junction",
    after_start:  "After Start (Interior)",
    before_end:   "Before End (Interior)",
    end:          "End Junction",
    after_end:    "After End (Resumed)",
  };
  return map[role] ?? role;
}

function EditBadge({ type, ev }: { type: string; ev?: { confidence?: number; evidence_z?: number | null } }) {
  const isLow = isEventLowConfidence(ev);
  const friendly = getFriendlyName(type);
  const confPct = typeof ev?.confidence === "number"
    ? ` (${(ev.confidence > 1.0 ? ev.confidence : ev.confidence * 100).toFixed(1)}%)`
    : "";

  if (isLow) {
    return (
      <Badge variant="outline" className="bg-muted text-muted-foreground border-muted-foreground/30 font-normal">
        Possible {friendly}{confPct} (low reliability)
      </Badge>
    );
  }

  const colorMap: Record<string, string> = {
    deletion:    "bg-red-600 hover:bg-red-700 text-white",
    scene_cut:   "bg-indigo-600 hover:bg-indigo-700 text-white",
    insertion:   "bg-blue-600 hover:bg-blue-700 text-white",
    duplication: "bg-purple-600 hover:bg-purple-700 text-white",
    frame_drop:    "bg-amber-600 hover:bg-amber-700 text-white",
    framedrop:     "bg-amber-600 hover:bg-amber-700 text-white",
    possible_edit: "bg-amber-600 hover:bg-amber-700 text-white",
  };
  const cls = colorMap[type.toLowerCase()] ?? "bg-secondary text-secondary-foreground";
  return <Badge className={cls}>{friendly}{confPct}</Badge>;
}

// ── Verdict badge ──────────────────────────────────────────────────────────
function VerdictBadge({
  events,
  cadenceDetected,
}: {
  events: EditEvent[];
  cadenceDetected?: boolean;
}) {
  const highCount = events.filter(isEventHighConfidence).length;
  const possibleCount = events.length - highCount;

  if (events.length === 0) {
    if (cadenceDetected) {
      return (
        <Badge className="bg-amber-600 hover:bg-amber-700 text-white text-xs font-semibold px-3 py-1 text-center whitespace-normal leading-tight">
          <AlertTriangle className="size-3 mr-1 shrink-0" />
          Possible edits - manual review needed
        </Badge>
      );
    }
    return (
      <Badge className="bg-green-600 hover:bg-green-700 text-white text-xs font-semibold px-3 py-1">
        <CheckCircle className="size-3 mr-1" />
        No edits detected
      </Badge>
    );
  }

  if (highCount > 0 && possibleCount > 0) {
    return (
      <Badge className="bg-red-600 hover:bg-red-700 text-white text-xs font-semibold px-3 py-1 pulse-ring text-center whitespace-normal leading-tight">
        <AlertTriangle className="size-3 mr-1 shrink-0" />
        {highCount} {highCount === 1 ? "edit" : "edits"} detected, {possibleCount} possible
      </Badge>
    );
  }

  if (highCount > 0) {
    return (
      <Badge className="bg-red-600 hover:bg-red-700 text-white text-xs font-semibold px-3 py-1 pulse-ring">
        <AlertTriangle className="size-3 mr-1" />
        {highCount} {highCount === 1 ? "edit" : "edits"} detected
      </Badge>
    );
  }

  return (
    <Badge className="bg-amber-600 hover:bg-amber-700 text-white text-xs font-semibold px-3 py-1 text-center whitespace-normal leading-tight">
      <AlertTriangle className="size-3 mr-1 shrink-0" />
      {possibleCount} possible {possibleCount === 1 ? "edit" : "edits"} - manual review
    </Badge>
  );
}

// ── Summary card ──────────────────────────────────────────────────────────
function SummaryCard({ label, icon: Icon, iconClass = "text-primary", children }: {
  label: string; icon: React.ComponentType<{ className?: string }>;
  iconClass?: string; children: React.ReactNode;
}) {
  return (
    <Card className="border-border/50 bg-card/80 backdrop-blur-sm card-elevated">
      <CardHeader className="pb-2">
        <CardTitle className="text-xs font-medium text-muted-foreground">{label}</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex items-center gap-2">
          <Icon className={`size-4 flex-shrink-0 ${iconClass}`} />
          {children}
        </div>
      </CardContent>
    </Card>
  );
}

// ── Events table row ──────────────────────────────────────────────────────
const EventRow = memo(function EventRow({ ev, idx, fps }: {
  ev: EditEvent; idx: number; fps: number;
}) {
  const ref = useRef<HTMLTableRowElement>(null);
  const inView = useInView(ref);
  const isLow = isEventLowConfidence(ev);
  const frameCount = ev.extracted_frames ? Object.keys(ev.extracted_frames).length : 0;

  return (
    <tr
      ref={ref}
      style={inView ? { animation: `slide-up-fade 180ms ease-out ${Math.min(idx * 30, 400)}ms both` } : {}}
      className={`hover:bg-muted/40 transition-colors duration-100 ${isLow ? "bg-amber-50/40 dark:bg-amber-950/20" : ""}`}
    >
      <td className="py-3 px-4 font-mono font-medium text-muted-foreground">{idx + 1}</td>
      <td className="py-3 px-4"><EditBadge type={ev.edit_type} ev={ev} /></td>
      <td className="py-3 px-4 font-mono text-sm">
        {ev.start_frame === ev.end_frame ? `Frame ${ev.start_frame}` : `${ev.start_frame} → ${ev.end_frame}`}
      </td>
      <td className="py-3 px-4 text-sm text-muted-foreground">
        {ev.start_time === ev.end_time ? `${ev.start_time.toFixed(3)}s` : `${ev.start_time.toFixed(3)}s – ${ev.end_time.toFixed(3)}s`}
      </td>
      <td className="py-3 px-4 text-sm">
        <span className={isLow ? "text-amber-700 dark:text-amber-400" : "font-medium"}>
          {(ev.confidence * 100).toFixed(1)}%
        </span>
        <span className="block text-[11px] text-muted-foreground">
          Confidence = class probability
        </span>
        {isLow && <span className="block text-[11px] text-amber-600 dark:text-amber-400">Manual review needed</span>}
        <span className="block text-[11px] text-muted-foreground capitalize">
          Reliability: {ev.reliability ?? computeClientReliability(ev.edit_type, ev.confidence)}
        </span>
      </td>
      <td className="py-3 px-4">
        {frameCount > 0 ? (
          <span className="text-xs bg-muted text-muted-foreground px-2 py-0.5 rounded font-mono">
            {frameCount} frames
          </span>
        ) : (
          <span className="text-xs text-muted-foreground">None</span>
        )}
      </td>
    </tr>
  );
});

// ── Cadence check card ────────────────────────────────────────────────────
function CadenceCard({ cadence }: { cadence: NonNullable<AnalysisResultsResponse["cadence"]> }) {
  return (
    <Card className="border-border/60 shadow-sm bg-card/80 backdrop-blur-sm">
      <CardHeader className="pb-3 pt-4 px-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className={`size-8 rounded-lg flex items-center justify-center transition-all
              ${cadence.detected ? "bg-amber-100 dark:bg-amber-950/50" : "bg-green-100 dark:bg-green-950/50"}`}>
              <Layers className={`size-4 ${cadence.detected ? "text-amber-600" : "text-green-600"}`} />
            </div>
            <CardTitle className="text-base font-semibold">Periodic frame removal check</CardTitle>
          </div>
          {cadence.checked ? (
            cadence.detected ? (
              <Badge className="bg-amber-500 hover:bg-amber-600 text-white">Detected</Badge>
            ) : (
              <Badge className="bg-emerald-600 hover:bg-emerald-700 text-white">Not detected</Badge>
            )
          ) : (
            <Badge variant="outline" className="text-muted-foreground">Not checked</Badge>
          )}
        </div>
      </CardHeader>
      <CardContent className="px-5 pb-4 space-y-3">
        {cadence.checked ? (
          cadence.detected ? (
            <div className="p-3 bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/50 rounded-xl text-amber-900 dark:text-amber-200">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="size-5 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="font-semibold text-sm">
                    Pattern consistent with periodic frame removal (period {cadence.period_frames} frames, strength {typeof cadence.comb === "number" ? cadence.comb.toFixed(2) : "N/A"})
                  </p>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs font-mono pt-1 text-amber-800 dark:text-amber-300">
                    <span>Period: {cadence.period_frames} frames</span>
                    <span>Harmonic Comb: {typeof cadence.comb === "number" ? cadence.comb.toFixed(3) : "—"}</span>
                    <span>Peakiness: {typeof cadence.peakiness === "number" ? cadence.peakiness.toFixed(3) : "—"}</span>
                    <span>Phase Contrast: {typeof cadence.phase_contrast === "number" ? cadence.phase_contrast.toFixed(3) : "—"}</span>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="p-3 bg-slate-50 dark:bg-slate-900/50 border border-border rounded-xl">
              <div className="flex items-start gap-2.5">
                <CheckCircle className="size-5 text-emerald-600 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="font-semibold text-sm">No periodic frame-removal pattern found</p>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs font-mono pt-1 text-muted-foreground">
                    <span>Best period candidate: {cadence.period_frames ?? "—"} frames</span>
                    <span>Comb: {typeof cadence.comb === "number" ? cadence.comb.toFixed(3) : "—"}</span>
                    <span>Peakiness: {typeof cadence.peakiness === "number" ? cadence.peakiness.toFixed(3) : "—"}</span>
                    <span>Phase Contrast: {typeof cadence.phase_contrast === "number" ? cadence.phase_contrast.toFixed(3) : "—"}</span>
                  </div>
                </div>
              </div>
            </div>
          )
        ) : (
          <div className="p-3 bg-muted/50 border border-border rounded-xl">
            <div className="flex items-start gap-2.5">
              <Info className="size-5 text-muted-foreground shrink-0 mt-0.5" />
              <div>
                <p className="font-medium text-sm">Not checked</p>
                <p className="text-xs text-muted-foreground mt-0.5">
                  {cadence.note || "Video has fewer than 40 frame pairs or cadence check was skipped."}
                </p>
              </div>
            </div>
          </div>
        )}
        <p className="text-xs text-muted-foreground flex items-center gap-1.5 pt-0.5">
          <Info className="size-3.5 text-muted-foreground shrink-0" />
          <span>Experimental check, tested on 50 short clips (10 positives); can flag videos with natural periodic motion.</span>
        </p>
      </CardContent>
    </Card>
  );
}

// ── Main page ──────────────────────────────────────────────────────────────
export function AnalysisPage() {
  const { id } = useParams();
  const [data, setData] = useState<AnalysisResultsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  // ⚠ Must be declared BEFORE any early return (Rules of Hooks)
  const [pdfDownloading, setPdfDownloading] = useState(false);
  // Lightbox state
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [lightboxFrames, setLightboxFrames] = useState<LightboxFrame[]>([]);
  const [lightboxIdx, setLightboxIdx] = useState(0);
  // Compare slider state (tracks which event is being compared)
  const [compareEventIdx, setCompareEventIdx] = useState<number | null>(null);
  // Backend health & PDF support check
  const [pdfSupported, setPdfSupported] = useState<boolean | null>(null);

  useEffect(() => {
    getHealth()
      .then((h) => {
        setPdfSupported(Array.isArray(h.features) && h.features.includes("report_pdf"));
      })
      .catch(() => {
        setPdfSupported(false);
      });
  }, []);

  useEffect(() => {
    if (!id) return;
    setLoading(true); setError(null);
    getResults(id)
      .then(setData)
      .catch(err => setError(err.message || "Failed to load video analysis"))
      .finally(() => setLoading(false));
  }, [id]);

  // ── Loading skeleton ─────────────────────────────────────────────────
  if (loading) {
    return (
      <div className="space-y-6" aria-busy="true" aria-label="Loading analysis results">
        <div className="flex items-center gap-3">
          <Skeleton className="h-9 w-32" />
          <div className="flex-1" />
          <Skeleton className="h-9 w-40" />
        </div>
        <div className="grid grid-cols-2 md:grid-cols-6 gap-4">
          {Array.from({ length: 6 }).map((_, i) => <CardSkeleton key={i} />)}
        </div>
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-12 w-full" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }

  if (error || !data || !data.summary) {
    return (
      <div className="text-center py-16 space-y-4 max-w-md mx-auto">
        <div className="mx-auto size-16 bg-red-100 dark:bg-red-950/40 rounded-full flex items-center justify-center">
          <AlertTriangle className="size-8 text-red-600 dark:text-red-400" />
        </div>
        <h2 className="text-xl font-bold">Analysis Not Found or Server Error</h2>
        <p className="text-sm text-muted-foreground">
          {error || "Could not retrieve analysis for this video. Make sure backend servers are running."}
        </p>
        <Button asChild className="bg-gradient-brand text-white hover:opacity-90 active:scale-95 transition-all">
          <Link to="/history">
            <ArrowLeft className="size-4 mr-2" />
            Back to History
          </Link>
        </Button>
      </div>
    );
  }

  const { summary, events, series } = data;
  const cadence = data.cadence || summary.cadence;
  const cadenceDetected = Boolean(cadence && cadence.detected);
  const highCount = events.filter(isEventHighConfidence).length;
  const possibleCount = events.length - highCount;
  const editsDetected = summary.edits_detected || events.length || 0;
  const isClean = editsDetected === 0 && !cadenceDetected;
  const lowConfEvents = events.filter(ev => isEventLowConfidence(ev));
  const hasLowConf = lowConfEvents.length > 0;

  const downloadReport = () => {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `analysis-report-${summary.video_id}-${summary.filename}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadPdfReport = async () => {
    if (!summary || !summary.video_id) return;
    try {
      setPdfDownloading(true);
      const pdfUrl = getReportPdfUrl(summary.video_id);
      const res = await fetch(pdfUrl);
      if (!res.ok) {
        let serverMessage = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (body && (body.error || body.reason || body.message)) {
            serverMessage = body.error || body.reason || body.message;
          }
        } catch {
          serverMessage = res.statusText || `HTTP ${res.status}`;
        }
        throw new Error(`Could not create the PDF: ${serverMessage} (HTTP ${res.status})`);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const safeName = (summary.filename || "video").replace(/[^a-zA-Z0-9._-]/g, "_");
      a.download = `VideoGuard_Report_${summary.video_id}_${safeName}.pdf`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      toast.success("PDF report downloaded successfully");
    } catch (err: any) {
      console.error("PDF download error:", err);
      toast.error(err.message || "Failed to download PDF report");
    } finally {
      setPdfDownloading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
        <div className="space-y-1">
          <Button asChild variant="ghost" size="sm"
            className="text-muted-foreground hover:text-foreground -ml-2 transition-colors">
            <Link to="/history">
              <ArrowLeft className="size-4 mr-1.5" />
              Back to History
            </Link>
          </Button>
          <h1 className="text-3xl font-black tracking-tight">Analysis Results</h1>
          <p className="text-muted-foreground font-mono text-sm">{summary.filename}</p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <Button
            onClick={downloadPdfReport}
            disabled={pdfDownloading || pdfSupported === false}
            variant="outline"
            className="border-border/60 hover:border-primary/40 hover:text-primary
                       hover:bg-primary/5 transition-all duration-150 active:scale-95 flex-shrink-0"
            title={pdfSupported === false ? "Backend is outdated - restart the server" : undefined}
          >
            {pdfDownloading ? (
              <Loader2 className="size-4 mr-2 animate-spin" />
            ) : (
              <FileText className="size-4 mr-2" />
            )}
            {pdfSupported === false
              ? "Backend is outdated - restart the server"
              : "Download PDF report"}
          </Button>
          <Button
            onClick={downloadReport}
            variant="outline"
            className="border-border/60 hover:border-primary/40 hover:text-primary
                       hover:bg-primary/5 transition-all duration-150 active:scale-95 flex-shrink-0"
          >
            <Download className="size-4 mr-2" />
            Download JSON Report
          </Button>
        </div>
      </div>

      {/* Summary cards */}
      <div className="grid grid-cols-2 md:grid-cols-6 gap-3">
        <SummaryCard label="Duration" icon={Clock} iconClass="text-primary">
          <span className="text-xl font-bold">
            <CountUpNum value={summary.duration} suffix="s" />
          </span>
        </SummaryCard>

        <SummaryCard label="Frame Rate" icon={Activity} iconClass="text-indigo-500">
          <span className="text-xl font-bold">{summary.fps} fps</span>
        </SummaryCard>

        <SummaryCard label="Total Frames" icon={Film} iconClass="text-primary">
          <span className="text-xl font-bold">
            <CountUpNum value={summary.total_frames} />
          </span>
        </SummaryCard>

        <SummaryCard
          label="Edits Detected"
          icon={AlertTriangle}
          iconClass={highCount > 0 ? "text-red-600" : (possibleCount > 0 || cadenceDetected) ? "text-amber-600" : "text-green-600"}
        >
          <span className={`text-xl font-bold ${highCount > 0 ? "text-red-600 dark:text-red-400" : (possibleCount > 0 || cadenceDetected) ? "text-amber-600 dark:text-amber-400" : "text-green-600 dark:text-green-400"}`}>
            <CountUpNum value={editsDetected} />
          </span>
        </SummaryCard>

        <SummaryCard label="Detection Score" icon={Sparkles} iconClass="text-purple-500">
          <span className="text-xl font-bold">
            {events.length === 0 || summary.confidence_score == null ? (
              <span title="No edit found at the current sensitivity">n/a</span>
            ) : (
              <CountUpNum value={Math.round(summary.confidence_score || 0)} suffix="%" />
            )}
          </span>
        </SummaryCard>

        <Card className="border-border/50 bg-card/80 backdrop-blur-sm card-elevated col-span-1">
          <CardHeader className="pb-2">
            <CardTitle className="text-xs font-medium text-muted-foreground">Verdict</CardTitle>
          </CardHeader>
          <CardContent className="flex items-center justify-center p-3 pt-0">
            <VerdictBadge events={events} cadenceDetected={cadenceDetected} />
          </CardContent>
        </Card>
      </div>

      {/* Timeline */}
      {events.length > 0 && (
        <Card className="border-border/50 shadow-sm bg-card/80 backdrop-blur-sm">
          <CardContent className="p-4">
            <VideoTimeline duration={summary.duration} events={events} />
          </CardContent>
        </Card>
      )}

      {/* Cadence card */}
      {cadence && <CadenceCard cadence={cadence} />}

      {/* Warning notes */}
      <div className="space-y-2">
        {hasLowConf && (
          <div className="flex items-center gap-2 text-xs text-amber-800 dark:text-amber-200
                          bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/50
                          rounded-xl p-3" role="alert">
            <AlertTriangle className="size-4 text-amber-600 dark:text-amber-400 flex-shrink-0" />
            <span className="font-medium">
              Note: One or more detected events have confidence below 50% (low reliability). These events need manual review.
            </span>
          </div>
        )}
        <div className="flex items-center gap-2 text-xs text-muted-foreground
                        bg-muted/40 border border-border/50 rounded-xl p-3">
          <Info className="size-4 flex-shrink-0" />
          <span>
            Detection covers cuts, insertions, duplicated frames and dropped frames.
            {isClean ? ` ${NO_EDITS_TEXT}` : " Not detecting an edit does not guarantee the video is authentic."}
          </span>
        </div>
      </div>

      {/* Tabs */}
      <Tabs defaultValue="events" className="space-y-4">
        <TabsList className="bg-muted/60 p-1 rounded-xl border border-border/50 h-auto gap-1">
          {[
            { value: "events",  label: `Detected Edits (${events.length})` },
            { value: "chart",   label: "Probability Curve" },
            { value: "frames",  label: "Junction Frames" },
            { value: "details", label: "Technical Details" },
          ].map(tab => (
            <TabsTrigger
              key={tab.value}
              value={tab.value}
              className="rounded-lg text-sm font-medium transition-all duration-150
                         data-[state=active]:bg-background data-[state=active]:shadow-sm
                         data-[state=active]:text-primary"
            >
              {tab.label}
            </TabsTrigger>
          ))}
        </TabsList>

        {/* Events tab */}
        <TabsContent value="events" className="space-y-4">
          {events.length === 0 ? (
            <Card className="border-green-200 dark:border-green-800/50 bg-green-50/50 dark:bg-green-950/20">
              <CardContent className="py-12 text-center space-y-3">
                <div className="mx-auto size-16 bg-green-100 dark:bg-green-950/40 rounded-full flex items-center justify-center">
                  <CheckCircle className="size-8 text-green-600 dark:text-green-400" />
                </div>
                <h3 className="text-lg font-semibold text-green-900 dark:text-green-200">No edits detected</h3>
                <p className="text-sm text-green-700 dark:text-green-300 max-w-md mx-auto">
                  {NO_EDITS_TEXT}
                  {summary.threshold_mode ? ` (threshold mode: ${summary.threshold_mode})` : ""}
                </p>
                <p className="text-xs text-green-700/80 dark:text-green-300/80">
                  No edit found at the current sensitivity · Confidence: n/a · Reliability: n/a
                </p>
              </CardContent>
            </Card>
          ) : (
            <div className="space-y-6">
              {/* Events table */}
              <Card className="border-border/50 bg-card/80 backdrop-blur-sm shadow-sm">
                <CardHeader>
                  <CardTitle className="text-base font-semibold flex items-center gap-2">
                    <Scissors className="size-4 text-primary" />
                    Edit Event Timeline
                  </CardTitle>
                  <CardDescription>Temporal boundaries and classifications identified by the two-stage model</CardDescription>
                </CardHeader>
                <CardContent className="p-0">
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead className="bg-muted/50 border-b border-border/50 text-muted-foreground">
                        <tr>
                          <th className="py-3 px-4 text-left font-medium">#</th>
                          <th className="py-3 px-4 text-left font-medium">Edit Type</th>
                          <th className="py-3 px-4 text-left font-medium">Frame Range</th>
                          <th className="py-3 px-4 text-left font-medium">Timestamp (sec)</th>
                          <th className="py-3 px-4 text-left font-medium">Detection score</th>
                          <th className="py-3 px-4 text-left font-medium">Frames Captured</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border/30">
                        {events.map((ev, idx) => (
                          <EventRow key={ev.segment_id ?? idx} ev={ev} idx={idx} fps={summary.fps} />
                        ))}
                      </tbody>
                    </table>
                  </div>
                </CardContent>
              </Card>

              {/* Evidence frames */}
              <div className="space-y-6">
                <h3 className="text-lg font-bold flex items-center gap-2">
                  <Layers className="size-5 text-primary" />
                  Captured Junction Frame Evidence
                </h3>
                {events.map((ev, idx) => {
                  const frameKeys = ev.extracted_frames ? Object.keys(ev.extracted_frames) : [];
                  if (frameKeys.length === 0) return null;
                  return (
                    <Card key={idx} className="border-border/50 shadow-sm bg-card/80 backdrop-blur-sm
                                               card-elevated">
                      <CardHeader className="bg-muted/40 border-b border-border/50 py-3 px-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2 flex-wrap">
                            <span className="font-semibold text-sm">Event {idx + 1}:</span>
                            <EditBadge type={ev.edit_type} ev={ev} />
                            <span className="text-xs text-muted-foreground font-mono">
                              (Frames {ev.start_frame} → {ev.end_frame} | {ev.start_time.toFixed(3)}s – {ev.end_time.toFixed(3)}s)
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            <Badge variant="outline" className="text-xs">
                              Reliability: {ev.reliability ?? computeClientReliability(ev.edit_type, ev.confidence)}{summary.threshold_mode ? ` · ${summary.threshold_mode}` : ""}
                            </Badge>
                            <Badge variant="outline" className={`text-xs ${isEventLowConfidence(ev) ? "border-amber-300 text-amber-700 bg-amber-50 dark:bg-amber-950/30 dark:text-amber-300" : ""}`}>
                              {(ev.confidence * 100).toFixed(1)}%
                            </Badge>
                          </div>
                        </div>
                      </CardHeader>
                      <CardContent className="p-4">
                        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                          {frameKeys.map(role => {
                            const fInfo = ev.extracted_frames![role];
                            return (
                              <div key={role} className="border border-slate-700 rounded-xl overflow-hidden
                                                          bg-slate-900 flex flex-col shadow-sm
                                                          hover:shadow-md transition-shadow duration-150">
                                <div className="p-2 bg-slate-800 text-slate-200 text-xs flex justify-between border-b border-slate-700">
                                  <span className="font-medium">{formatRoleLabel(role)}</span>
                                  <span className="font-mono bg-slate-900 px-1.5 py-0.5 rounded text-[11px]">f{fInfo.frame}</span>
                                </div>
                                <div className="aspect-video bg-black flex items-center justify-center overflow-hidden">
                                  <FrameImage src={getFrameUrl(fInfo.url, summary.video_id)} alt={`${role} frame ${fInfo.frame}`} />
                                </div>
                                <div className="p-1.5 bg-slate-800/80 text-[11px] text-slate-300 flex justify-between">
                                  <span>Time: {(fInfo.frame / summary.fps).toFixed(3)}s</span>
                                  <span className="text-slate-400 truncate max-w-[140px]">{fInfo.filename}</span>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            </div>
          )}
        </TabsContent>

        {/* Chart tab */}
        <TabsContent value="chart" className="space-y-4">
          <Card className="border-border/50 shadow-sm bg-card/80 backdrop-blur-sm">
            <CardHeader>
              <CardTitle className="text-base font-semibold">Cut Probability Across Frame Pairs</CardTitle>
              <CardDescription>
                Downsampled prediction series from the Stage 1 Cut Detector with detected event boundaries
              </CardDescription>
            </CardHeader>
            <CardContent>
              {!series || series.length === 0 ? (
                <div className="py-16 text-center text-muted-foreground text-sm">
                  No probability series data available for this video.
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="h-[360px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={series} margin={{ top: 15, right: 25, left: 0, bottom: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--border)" />
                        <XAxis dataKey="frame" label={{ value: "Frame Index", position: "insideBottom", offset: -10 }}
                          tick={{ fontSize: 11, fill: "var(--muted-foreground)" }} />
                        <YAxis domain={[0, 1]} label={{ value: "Cut Probability", angle: -90, position: "insideLeft" }}
                          tick={{ fontSize: 11, fill: "var(--muted-foreground)" }} />
                        <RechartsTooltip
                          formatter={(value: any) => [`${(Number(value) * 100).toFixed(2)}%`, "Cut Probability"]}
                          labelFormatter={label => `Frame #${label}`}
                          contentStyle={{ background: "var(--popover)", border: "1px solid var(--border)", borderRadius: "8px" }}
                        />
                        <Legend verticalAlign="top" height={36} />
                        <Line type="monotone" dataKey="prob" name="Cut Probability"
                          stroke="var(--chart-1)" strokeWidth={2} dot={false}
                          isAnimationActive={true} animationDuration={800} />
                        {events.map((ev, i) => (
                          <ReferenceLine key={`ref-s-${i}`} x={ev.start_frame} stroke="#ef4444"
                            strokeDasharray="4 4"
                            label={{ value: `${getFriendlyName(ev.edit_type)} (f${ev.start_frame})`, fill: "#dc2626", fontSize: 11, position: "top" }}
                          />
                        ))}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="text-xs text-muted-foreground bg-muted/40 p-3 rounded-xl flex items-center gap-2">
                    <Info className="size-4 text-primary flex-shrink-0" />
                    <span>Dashed red lines mark the exact frames where junction cuts or edit transitions were identified by the model.</span>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* Frames tab */}
        <TabsContent value="frames" className="space-y-4">
          <Card className="border-border/50 shadow-sm bg-card/80 backdrop-blur-sm">
            <CardHeader>
              <CardTitle className="text-base font-semibold">Saved Frame Evidence</CardTitle>
              <CardDescription>
                All extracted junction frames — click any frame to enlarge. Use Compare to view before/after side-by-side.
              </CardDescription>
            </CardHeader>
            <CardContent>
              {events.length === 0 ? (
                <p className="text-sm text-muted-foreground py-8 text-center">
                  No edit junctions were detected in this video, so no anomaly frames were saved.
                </p>
              ) : (
                <div className="space-y-8">
                  {events.map((ev, evIdx) => {
                    const frameEntries = ev.extracted_frames
                      ? Object.entries(ev.extracted_frames)
                      : [];
                    if (frameEntries.length === 0) return null;

                    // Build frames array for lightbox
                    const lbFrames: LightboxFrame[] = frameEntries.map(([role, fInfo]) => ({
                      url: getFrameUrl(fInfo.url, summary.video_id),
                      label: `${formatRoleLabel(role)} (Event ${evIdx + 1})`,
                      frame: fInfo.frame,
                    }));

                    // Check if we can compare (need before + junction or similar pair)
                    const beforeEntry = frameEntries.find(([r]) => r === "before" || r === "before_start");
                    const afterEntry  = frameEntries.find(([r]) => r === "junction" || r === "after" || r === "start");
                    const canCompare  = !!(beforeEntry && afterEntry);
                    const isComparing = compareEventIdx === evIdx;

                    return (
                      <div key={evIdx} className="space-y-3">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-semibold text-sm">Event {evIdx + 1}:</span>
                          <EditBadge type={ev.edit_type} ev={ev} />
                          <span className="text-xs text-muted-foreground font-mono">
                            Frames {ev.start_frame} → {ev.end_frame}
                          </span>
                          {canCompare && (
                            <Button
                              size="sm"
                              variant="outline"
                              className="ml-auto text-xs border-border/60 hover:border-primary/40 hover:text-primary
                                         hover:bg-primary/5 active:scale-95 transition-all h-7 px-2"
                              onClick={() => setCompareEventIdx(isComparing ? null : evIdx)}
                            >
                              <SplitSquareHorizontal className="size-3 mr-1" />
                              {isComparing ? "Hide Compare" : "Compare"}
                            </Button>
                          )}
                        </div>

                        {/* Before/After compare slider */}
                        {isComparing && canCompare && beforeEntry && afterEntry && (
                          <CompareSlider
                            beforeUrl={getFrameUrl(beforeEntry[1].url, summary.video_id)}
                            afterUrl={getFrameUrl(afterEntry[1].url, summary.video_id)}
                            beforeLabel={formatRoleLabel(beforeEntry[0])}
                            afterLabel={formatRoleLabel(afterEntry[0])}
                            className="max-h-[400px]"
                          />
                        )}

                        {/* Frame grid */}
                        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                          {frameEntries.map(([role, fInfo], frameIdx) => (
                            <Card
                              key={role}
                              className="overflow-hidden border-border/50 shadow-sm bg-card/80 card-elevated
                                         cursor-pointer group hover:ring-2 hover:ring-primary/40 transition-all"
                              onClick={() => {
                                setLightboxFrames(lbFrames);
                                setLightboxIdx(frameIdx);
                                setLightboxOpen(true);
                              }}
                              role="button"
                              tabIndex={0}
                              onKeyDown={e => {
                                if (e.key === "Enter" || e.key === " ") {
                                  e.preventDefault();
                                  setLightboxFrames(lbFrames);
                                  setLightboxIdx(frameIdx);
                                  setLightboxOpen(true);
                                }
                              }}
                              aria-label={`Enlarge ${formatRoleLabel(role)}`}
                            >
                              <div className="p-2.5 bg-muted/50 border-b border-border/50 flex justify-between items-center text-xs">
                                <span className="font-semibold text-muted-foreground">{formatRoleLabel(role)}</span>
                                <div className="flex items-center gap-1">
                                  <Maximize2 className="size-3 text-muted-foreground/60 group-hover:text-primary transition-colors" />
                                  <Badge variant="outline" className="font-mono text-[11px]">Frame {fInfo.frame}</Badge>
                                </div>
                              </div>
                              <div className="aspect-video bg-black flex items-center justify-center overflow-hidden">
                                <FrameImage src={getFrameUrl(fInfo.url, summary.video_id)} alt={fInfo.filename} />
                              </div>
                              <div className="p-2 text-xs text-muted-foreground flex justify-between">
                                <span>{(fInfo.frame / summary.fps).toFixed(3)}s</span>
                                <span className="font-mono text-[10px] truncate max-w-[160px]">{fInfo.filename}</span>
                              </div>
                            </Card>
                          ))}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* Technical details tab */}
        <TabsContent value="details" className="space-y-4">
          <Card className="border-border/50 shadow-sm bg-card/80 backdrop-blur-sm">
            <CardHeader>
              <CardTitle className="text-base font-semibold">Technical Parameters &amp; Model Card</CardTitle>
              <CardDescription>Metadata from the active AI detection engine and database record</CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div>
                <h3 className="font-semibold text-sm mb-3">Model Specifications</h3>
                <div className="grid md:grid-cols-2 gap-4 text-sm">
                  {[
                    ["Detection Model", summary.model_name || "VideoEditDetect v3"],
                    ["Model Version",   summary.model_version || "3.0.0"],
                    ["Threshold Mode",  summary.threshold_mode || "balanced"],
                    ["Architecture",    "Two-Stage (RF Cut + Decision Cascade + FD)"],
                    ["Training Data",   summary.training_data_description || data.training_data_description || "synthetic smoke-test clips"],
                    ["Feature Dimensions", "837 (27 features × 31 temporal window)"],
                    ["Frame Rate",         `${summary.fps} FPS`],
                    ["Total Analyzed",     `${summary.total_frames} frames`],
                    ["Cut Threshold",      "0.35"],
                    ["FD Threshold",       "0.20"],
                    ["Cadence Comb",       cadence?.thresholds?.comb !== undefined ? String(cadence.thresholds.comb) : "0.15"],
                    ["Cadence Peakiness",  cadence?.thresholds?.peakiness !== undefined ? String(cadence.thresholds.peakiness) : "0.05"],
                    ["Cadence Contrast",   cadence?.thresholds?.phase_contrast !== undefined ? String(cadence.thresholds.phase_contrast) : "0.05"],
                  ].map(([k, v]) => (
                    <div key={k} className="flex justify-between border-b border-border/40 pb-1.5">
                      <span className="text-muted-foreground">{k}:</span>
                      <span className="font-medium text-right max-w-[200px] truncate" title={v}>{v}</span>
                    </div>
                  ))}
                </div>

                {(() => {
                  const trainingDesc = summary.training_data_description || data.training_data_description || "synthetic test clips";
                  const isReal = trainingDesc.toLowerCase().includes("real");
                  return (
                    <div className={`mt-4 p-3 rounded-xl text-xs flex items-center gap-2 ${
                      isReal ? "bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-800/50 text-emerald-800 dark:text-emerald-200"
                             : "bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/50 text-amber-800 dark:text-amber-200"}`}>
                      <Info className={`size-4 flex-shrink-0 ${isReal ? "text-emerald-600" : "text-amber-600"}`} />
                      <span>
                        {trainingDesc.toLowerCase().startsWith("model trained on") ? trainingDesc : `Model trained on ${trainingDesc}`}
                      </span>
                    </div>
                  );
                })()}
              </div>

              <Separator />

              <div>
                <h3 className="font-semibold text-sm mb-3">Pipeline Features Extracted</h3>
                <div className="grid sm:grid-cols-2 md:grid-cols-3 gap-2 text-xs">
                  {[
                    "HSV Histogram Distance",
                    "Structural Similarity (SSIM)",
                    "Mean Absolute Pixel Difference",
                    "Sobel Edge Magnitude Difference",
                    "DCT Perceptual Hash (pHash)",
                    "Farnebäck Optical Flow",
                    "Rolling Median Context (k=5)",
                    "Per-Video Robust Normalization",
                    "Long-Context Step Features (w=15)",
                    "pHash Self-Similarity & Lag Run",
                    "Junction Peak Snapping (±2 pairs)",
                    "Temporal Rule-Based Cascade",
                    "Periodic Cadence & Drop Comb (v2)",
                  ].map(feat => (
                    <div key={feat} className="flex items-center gap-2 bg-muted/50 border border-border/40 p-2 rounded-lg">
                      <CheckCircle className="size-3.5 text-primary flex-shrink-0" />
                      <span className="font-medium text-foreground/80">{feat}</span>
                    </div>
                  ))}
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>

      {/* Evidence frame lightbox */}
      <FrameLightbox
        frames={lightboxFrames}
        initialIndex={lightboxIdx}
        open={lightboxOpen}
        onClose={() => setLightboxOpen(false)}
      />
    </div>
  );
}
