import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router";
import { Button } from "../components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "../components/ui/card";
import { Label } from "../components/ui/label";
import { Input } from "../components/ui/input";
import {
  Upload, FileVideo, X, CheckCircle, AlertCircle, RotateCcw, Loader2, Cpu,
} from "lucide-react";
import { toast } from "sonner";
import { uploadVideo, getStatus } from "../lib/api";
import { usePrefersReducedMotion } from "../hooks/useAnimations";

const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv", ".webm"];
const MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024;

// ── Upload progress ring (SVG) ───────────────────────────────────────────────
function ProgressRing({ value, size = 72, strokeWidth = 6, color = "var(--primary)" }: {
  value: number; size?: number; strokeWidth?: number; color?: string;
}) {
  const r = (size - strokeWidth * 2) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ - (value / 100) * circ;

  return (
    <svg width={size} height={size} className="rotate-[-90deg]" aria-hidden="true">
      <circle cx={size / 2} cy={size / 2} r={r} fill="none"
        stroke="currentColor" strokeWidth={strokeWidth} className="text-muted/30" />
      <circle
        cx={size / 2} cy={size / 2} r={r} fill="none"
        stroke={color} strokeWidth={strokeWidth}
        strokeDasharray={circ} strokeDashoffset={offset}
        strokeLinecap="round"
        style={{ transition: "stroke-dashoffset 300ms ease-out" }}
      />
    </svg>
  );
}

// ── Step indicator ────────────────────────────────────────────────────────────
const STEPS = [
  { key: "uploading",   label: "Uploading",    short: "Upload" },
  { key: "processing",  label: "Decoding",     short: "Decode" },
  { key: "detecting",   label: "AI Detecting", short: "Detect" },
  { key: "completed",   label: "Report Ready", short: "Done"   },
];

type FlowStatus = "idle" | "uploading" | "processing" | "completed" | "failed";

function getStepIndex(status: FlowStatus, progress: number): number {
  switch (status) {
    case "uploading":
      return 0;
    case "processing":
      if (progress < 25) return 1; // Decode phase
      if (progress < 95) return 2; // AI detection & cadence phase
      return 3;                    // Done phase
    case "completed":
      return 3;
    default:
      return -1;
  }
}

function StepIndicator({ status, progress }: { status: FlowStatus; progress: number }) {
  const reduced = usePrefersReducedMotion();
  const activeIdx = getStepIndex(status, progress);

  return (
    <div className="flex items-center gap-0 w-full" role="list" aria-label="Upload progress steps">
      {STEPS.map((step, i) => {
        const done   = i < activeIdx;
        const active = i === activeIdx;
        const future = i > activeIdx;

        return (
          <div key={step.key} className="flex items-center flex-1 min-w-0" role="listitem">
            {/* Circle */}
            <div className="flex flex-col items-center gap-1 flex-shrink-0">
              <div
                className={`size-8 rounded-full flex items-center justify-center text-xs font-bold
                  transition-all duration-250
                  ${done   ? "bg-primary text-primary-foreground" : ""}
                  ${active ? `bg-primary text-primary-foreground ${reduced ? "" : "step-pulse"}` : ""}
                  ${future ? "bg-muted text-muted-foreground" : ""}
                `}
              >
                {done ? <CheckCircle className="size-4" /> : <span>{i + 1}</span>}
              </div>
              <span
                className={`text-[11px] font-medium whitespace-nowrap
                  ${active ? "text-primary" : done ? "text-primary/70" : "text-muted-foreground"}`}
              >
                {step.short}
              </span>
            </div>

            {/* Connector line (not after last) */}
            {i < STEPS.length - 1 && (
              <div className="flex-1 h-0.5 mx-2 relative overflow-hidden rounded-full bg-muted">
                <div
                  className={`absolute inset-y-0 left-0 rounded-full bg-primary
                    transition-all duration-400 ease-out`}
                  style={{ width: done ? "100%" : active ? "50%" : "0%" }}
                />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

// ── File card (slide-in) ──────────────────────────────────────────────────────
function FileCard({
  file, status, onRemove,
}: {
  file: File; status: FlowStatus; onRemove: () => void;
}) {
  // Renamed from isBusy → fileCardBusy to avoid a Safari TDZ collision
  // when two const declarations share the same name in different closures
  // of the same module (Safari evaluates module-level bindings differently).
  const fileCardBusy = status === "uploading" || status === "processing";
  return (
    <div
      className="flex items-center gap-4 p-4 rounded-xl border border-border bg-muted/40
                 animate-slide-up-fade"
      style={{ animationDuration: "180ms" }}
    >
      <div
        className={`size-12 rounded-lg flex items-center justify-center flex-shrink-0
          ${status === "completed" ? "bg-green-100 dark:bg-green-950/40" :
            status === "failed"    ? "bg-red-100 dark:bg-red-950/40" :
                                     "bg-primary/10"}`}
      >
        {status === "completed" ? (
          <CheckCircle className="size-6 text-green-600 dark:text-green-400" />
        ) : status === "failed" ? (
          <AlertCircle className="size-6 text-red-600 dark:text-red-400" />
        ) : (
          <FileVideo className="size-6 text-primary" />
        )}
      </div>

      <div className="flex-1 min-w-0">
        <p className="font-medium text-sm truncate">{file.name}</p>
        <p className="text-xs text-muted-foreground">
          {(file.size / (1024 * 1024)).toFixed(1)} MB
        </p>
      </div>

      {!fileCardBusy && (
        <Button
          variant="ghost"
          size="icon"
          onClick={onRemove}
          className="text-muted-foreground hover:text-destructive hover:bg-destructive/10
                     transition-colors duration-150 flex-shrink-0"
          aria-label="Remove file"
        >
          <X className="size-4" />
        </Button>
      )}
    </div>
  );
}

// ── Main page ─────────────────────────────────────────────────────────────────
export function UploadPage() {
  const navigate = useNavigate();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [requestedBy, setRequestedBy] = useState("");
  const [caseRef, setCaseRef] = useState("");
  const [requestedByTouched, setRequestedByTouched] = useState(false);
  const [caseRefTouched, setCaseRefTouched] = useState(false);
  const [status, setStatus] = useState<FlowStatus>("idle");
  const [uploadProgress, setUploadProgress] = useState(0);
  const [processingProgress, setProcessingProgress] = useState(0);
  const [displayProgress, setDisplayProgress] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const pollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const progressTickerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const isBusy = status === "uploading" || status === "processing";
  const curProgress = status === "uploading" ? uploadProgress : displayProgress;

  useEffect(() => {
    return () => {
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
      if (progressTickerRef.current) clearInterval(progressTickerRef.current);
    };
  }, []);

  // Smooth progressive ticker during AI processing
  useEffect(() => {
    if (status !== "processing") {
      if (progressTickerRef.current) {
        clearInterval(progressTickerRef.current);
        progressTickerRef.current = null;
      }
      return;
    }

    progressTickerRef.current = setInterval(() => {
      setDisplayProgress((prev) => {
        // If backend reported high progress (>=95) or finished, accelerate to catch up
        if (processingProgress >= 95) {
          if (prev < processingProgress) {
            return Math.min(processingProgress, prev + 2);
          }
          return prev;
        }

        // If backend progress jumped ahead, smoothly catch up
        if (processingProgress > prev) {
          return prev + 1;
        }

        // While AI is extracting 27 features and running cascade (typically 30-50s),
        // smoothly increment 1% at a time up to 94% so the user sees steady, continuous progress
        if (prev < 94) {
          return prev + 1;
        }

        return prev;
      });
    }, 450);

    return () => {
      if (progressTickerRef.current) {
        clearInterval(progressTickerRef.current);
        progressTickerRef.current = null;
      }
    };
  }, [status, processingProgress]);

  const validateFile = (file: File): boolean => {
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      toast.error(`Unsupported format (${ext}). Supported formats: MP4, MOV, AVI, MKV, WebM.`);
      return false;
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      toast.error("File exceeds the 500MB maximum size limit.");
      return false;
    }
    return true;
  };

  const getRequestedByError = (val: string): string | null => {
    const reqTrim = val.trim();
    if (!reqTrim) {
      return "Requested by (full name) is required.";
    }
    if (reqTrim.length < 2 || reqTrim.length > 80) {
      return "Must be between 2 and 80 characters.";
    }
    if (/<[a-z][\s\S]*>/i.test(reqTrim) || /[<>]/.test(reqTrim)) {
      return "HTML tags are not allowed.";
    }
    return null;
  };

  const getCaseRefError = (val: string): string | null => {
    const caseTrim = val.trim();
    if (!caseTrim) return null;
    if (caseTrim.length < 2 || caseTrim.length > 80) {
      return "Must be between 2 and 80 characters.";
    }
    if (/<[a-z][\s\S]*>/i.test(caseTrim) || /[<>]/.test(caseTrim)) {
      return "HTML tags are not allowed.";
    }
    return null;
  };

  const requestedByError = requestedByTouched || requestedBy.length > 0 ? getRequestedByError(requestedBy) : null;
  const caseRefError = caseRefTouched || caseRef.length > 0 ? getCaseRefError(caseRef) : null;

  const isRequestedByValid = getRequestedByError(requestedBy) === null;
  const isCaseRefValid = getCaseRefError(caseRef) === null;
  const isUploadDisabled = !selectedFile || isBusy || !isRequestedByValid || !isCaseRefValid;

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault(); e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") setDragActive(true);
    else if (e.type === "dragleave") setDragActive(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault(); e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files?.[0]) {
      const file = e.dataTransfer.files[0];
      if (validateFile(file)) { setSelectedFile(file); setStatus("idle"); setErrorMessage(null); }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) {
      const file = e.target.files[0];
      if (validateFile(file)) { setSelectedFile(file); setStatus("idle"); setErrorMessage(null); }
    }
  };

  const removeFile = () => {
    if (pollTimerRef.current) { clearInterval(pollTimerRef.current); pollTimerRef.current = null; }
    if (progressTickerRef.current) { clearInterval(progressTickerRef.current); progressTickerRef.current = null; }
    setSelectedFile(null); setStatus("idle");
    setUploadProgress(0); setProcessingProgress(0); setDisplayProgress(0); setErrorMessage(null);
  };

  const startPolling = (videoId: number) => {
    setStatus("processing"); setProcessingProgress(5); setDisplayProgress(5);
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);

    pollTimerRef.current = setInterval(async () => {
      try {
        const res = await getStatus(videoId);
        if (res.progress !== undefined) setProcessingProgress(res.progress);
        if (res.status === "completed") {
          clearInterval(pollTimerRef.current!);
          if (progressTickerRef.current) {
            clearInterval(progressTickerRef.current);
            progressTickerRef.current = null;
          }
          setStatus("completed");
          setProcessingProgress(100);
          setDisplayProgress(100);
          toast.success("Analysis complete! Loading results…");
          setTimeout(() => navigate(`/analysis/${videoId}`), 600);
        } else if (res.status === "failed") {
          clearInterval(pollTimerRef.current!);
          if (progressTickerRef.current) {
            clearInterval(progressTickerRef.current);
            progressTickerRef.current = null;
          }
          setStatus("failed");
          const msg = res.error || "Video analysis failed in AI Service.";
          setErrorMessage(msg); toast.error(msg);
        }
      } catch (e) { console.warn("Polling error:", e); }
    }, 1000);
  };

  const handleUpload = async () => {
    setRequestedByTouched(true);
    setCaseRefTouched(true);
    if (!isRequestedByValid || !isCaseRefValid) {
      toast.error("Please provide valid requester details before uploading.");
      return;
    }
    if (!selectedFile) { toast.error("Please select a video file"); return; }
    setStatus("uploading"); setUploadProgress(0); setProcessingProgress(0); setDisplayProgress(0); setErrorMessage(null);
    try {
      const response = await uploadVideo(
        selectedFile,
        { requested_by: requestedBy.trim(), case_ref: caseRef.trim() },
        (pct) => setUploadProgress(pct)
      );
      setUploadProgress(100);
      toast.info("Upload complete. Running AI model analysis…");
      startPolling(response.video_id);
    } catch (err: any) {
      setStatus("failed");
      const msg = err.message || "Upload failed. Please check backend connection.";
      setErrorMessage(msg); toast.error(msg);
    }
  };

  return (
    <div className="max-w-2xl mx-auto space-y-8">
      {/* Header */}
      <div className="text-center space-y-2">
        <h1 className="text-4xl font-black tracking-tight">Upload Video for Analysis</h1>
        <p className="text-muted-foreground">
          Upload your video to detect cuts, insertions, duplicated, and dropped frames
        </p>
      </div>

      {/* Main card */}
      <Card className="border-border/60 shadow-md bg-card/90 backdrop-blur-sm">
        <CardHeader>
          <CardTitle className="text-lg font-semibold">Video File & Case Details</CardTitle>
          <CardDescription>
            Supported formats: MP4, MOV, AVI, MKV, WebM &mdash; Max 500MB
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          {/* Requester Details */}
          <div className="space-y-4 p-4 rounded-xl bg-muted/40 border border-border/60">
            <div className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
              Requester &amp; Case Information
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <Label htmlFor="requested-by" className="text-sm font-medium">
                  Requested by (full name) <span className="text-destructive">*</span>
                </Label>
                <Input
                  id="requested-by"
                  placeholder="e.g. Jane Doe"
                  value={requestedBy}
                  onChange={(e) => {
                    setRequestedBy(e.target.value);
                    setRequestedByTouched(true);
                  }}
                  onBlur={() => setRequestedByTouched(true)}
                  disabled={isBusy}
                  className={requestedByError ? "border-destructive focus-visible:ring-destructive" : ""}
                />
                {requestedByError && (
                  <p className="text-xs text-destructive">{requestedByError}</p>
                )}
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="case-ref" className="text-sm font-medium">
                  Organization / case reference <span className="text-xs text-muted-foreground font-normal">(optional)</span>
                </Label>
                <Input
                  id="case-ref"
                  placeholder="e.g. Cyber Forensics / Case #4082"
                  value={caseRef}
                  onChange={(e) => {
                    setCaseRef(e.target.value);
                    setCaseRefTouched(true);
                  }}
                  onBlur={() => setCaseRefTouched(true)}
                  disabled={isBusy}
                  className={caseRefError ? "border-destructive focus-visible:ring-destructive" : ""}
                />
                {caseRefError && (
                  <p className="text-xs text-destructive">{caseRefError}</p>
                )}
              </div>
            </div>
          </div>

          {/* Drop zone */}
          <div
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            role="button"
            tabIndex={0}
            aria-label="Drop zone — drag a video file here or click to browse"
            onKeyDown={e => { if (e.key === "Enter" || e.key === " ") document.getElementById("file-upload")?.click(); }}
            className={`relative border-2 border-dashed rounded-2xl p-10 text-center
              transition-all duration-250 cursor-pointer select-none
              focus-visible:outline-2 focus-visible:outline-ring
              ${dragActive
                ? "border-primary bg-primary/8 border-pulse scale-[1.01]"
                : selectedFile
                  ? "border-primary/40 bg-primary/4"
                  : "border-border hover:border-primary/50 hover:bg-primary/4"
              }`}
          >
            {!selectedFile ? (
              <div className="space-y-4">
                <div
                  className={`mx-auto size-16 rounded-full flex items-center justify-center
                    bg-primary/10 transition-transform duration-250
                    ${dragActive ? "scale-110" : ""}`}
                >
                  <Upload className={`size-8 text-primary transition-transform duration-250 ${dragActive ? "scale-110" : ""}`} />
                </div>
                <div className="space-y-1">
                  <p className="text-base font-medium">Drag & drop your video here</p>
                  <p className="text-sm text-muted-foreground">or</p>
                </div>
                <Label htmlFor="file-upload">
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => document.getElementById("file-upload")?.click()}
                    className="border-primary/30 text-primary hover:bg-primary/10
                               hover:border-primary/60 transition-all duration-150 active:scale-95"
                  >
                    <FileVideo className="size-4 mr-2" />
                    Browse Files
                  </Button>
                </Label>
                <input
                  id="file-upload" type="file"
                  accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
              </div>
            ) : (
              <FileCard file={selectedFile} status={status} onRemove={removeFile} />
            )}
          </div>

          {/* Step indicator (shown when busy or done) */}
          {(isBusy || status === "completed") && (
            <div
              className="animate-slide-up-fade"
              style={{ animationDuration: "180ms" }}
            >
              <StepIndicator status={status} progress={curProgress} />
            </div>
          )}

          {/* Progress ring + label */}
          {isBusy && (
            <div
              className="flex flex-col items-center gap-3 py-2 animate-slide-up-fade"
              style={{ animationDuration: "180ms" }}
            >
              <div className="relative">
                <ProgressRing value={curProgress} size={80} strokeWidth={7} />
                <div className="absolute inset-0 flex items-center justify-center">
                  <span className="text-sm font-bold tabular-nums">{curProgress}%</span>
                </div>
              </div>
              <p className="text-sm text-muted-foreground flex items-center gap-2">
                {status === "uploading" ? (
                  <><Loader2 className="size-4 animate-spin text-primary" /> Sending file to server…</>
                ) : curProgress < 25 ? (
                  <><Loader2 className="size-4 animate-spin text-primary" /> Decoding video frames &amp; keyframes…</>
                ) : curProgress < 65 ? (
                  <><Cpu className="size-4 text-primary animate-pulse" /> Extracting 27 frame-pair features (optical flow, SSIM, pHash)…</>
                ) : curProgress < 90 ? (
                  <><Cpu className="size-4 text-primary animate-pulse" /> Running two-stage AI detection cascade…</>
                ) : curProgress < 98 ? (
                  <><Cpu className="size-4 text-primary animate-pulse" /> Verifying cadence &amp; periodic frame anomalies…</>
                ) : (
                  <><CheckCircle className="size-4 text-primary" /> Finalizing report &amp; evidence artifacts…</>
                )}
              </p>
            </div>
          )}

          {/* Error state */}
          {status === "failed" && (
            <div
              className="p-4 rounded-xl bg-destructive/8 border border-destructive/30
                         text-destructive space-y-2 animate-slide-up-fade"
              style={{ animationDuration: "180ms" }}
              role="alert"
            >
              <div className="flex items-center gap-2 font-semibold text-sm">
                <AlertCircle className="size-5 flex-shrink-0" />
                Analysis Failed
              </div>
              <p className="text-sm pl-7 text-destructive/80">{errorMessage || "An unexpected error occurred."}</p>
            </div>
          )}

          {/* Action buttons */}
          <div className="flex gap-3 pt-1">
            {status === "failed" ? (
              <>
                <Button
                  onClick={handleUpload}
                  className="flex-1 bg-gradient-brand text-white hover:opacity-90
                             transition-all duration-150 active:scale-95"
                  size="lg"
                >
                  <RotateCcw className="size-4 mr-2" />
                  Retry Analysis
                </Button>
                <Button onClick={removeFile} variant="outline" size="lg"
                  className="hover:border-primary/40 transition-all duration-150">
                  Choose Another File
                </Button>
              </>
            ) : (
              <Button
                onClick={handleUpload}
                disabled={isUploadDisabled}
                size="lg"
                className="flex-1 bg-gradient-brand text-white hover:opacity-90
                           transition-all duration-150 active:scale-95
                           disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {status === "uploading" ? (
                  <><Loader2 className="size-4 mr-2 animate-spin" />Uploading… ({uploadProgress}%)</>
                ) : status === "processing" ? (
                  <><Loader2 className="size-4 mr-2 animate-spin" />Analyzing… ({curProgress}%)</>
                ) : (
                  <><Upload className="size-4 mr-2" />Upload &amp; Analyze</>
                )}
              </Button>
            )}
          </div>
        </CardContent>
      </Card>

      {/* Info cards */}
      <div className="grid md:grid-cols-3 gap-4">
        {[
          {
            title: "Feature Extraction",
            body: "Extracts 27 pairwise features including optical flow, SSIM, pHash, and rolling context",
          },
          {
            title: "Two-Stage AI Detection",
            body: "Class-agnostic junction detector paired with temporal decision cascade and frame-drop detector",
          },
          {
            title: "Junction Frame Viewer",
            body: "Inspects extracted before, junction, and after frames with exact timestamps and cut probabilities",
          },
        ].map((card, i) => (
          <Card
            key={card.title}
            className="border-border/50 bg-card/70 backdrop-blur-sm
                       card-elevated transition-all duration-250"
            style={{ animationDelay: `${Math.min(i * 40, 400)}ms` }}
          >
            <CardHeader className="pb-2">
              <CardTitle className="text-sm font-semibold">{card.title}</CardTitle>
            </CardHeader>
            <CardContent>
              <p className="text-xs text-muted-foreground leading-relaxed">{card.body}</p>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
