import { useState, useEffect, useRef, memo } from "react";
import { Link } from "react-router";
import { Button } from "../components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "../components/ui/card";
import { Badge } from "../components/ui/badge";
import { Input } from "../components/ui/input";
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from "../components/ui/select";
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent,
  AlertDialogDescription, AlertDialogFooter, AlertDialogHeader,
  AlertDialogTitle, AlertDialogTrigger,
} from "../components/ui/alert-dialog";
import {
  FileVideo, Search, Trash2, Eye, Calendar, AlertTriangle, CheckCircle,
  Upload, Loader2, Clock, AlertCircle, TrendingUp,
} from "lucide-react";
import { toast } from "sonner";
import { listVideos, deleteVideo, fetchStats, type VideoRecord, type Stats } from "../lib/api";
import { useInView, useCountUp } from "../hooks/useAnimations";

// ── Animated stat card ────────────────────────────────────────────────────
function StatCard({ value, label, icon: Icon, iconClass = "text-primary" }: {
  value: number; label: string;
  icon: React.ComponentType<{ className?: string }>; iconClass?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref);
  const count = useCountUp(value, 600, inView);

  return (
    <Card ref={ref} className="border-border/50 bg-card/80 backdrop-blur-sm card-elevated">
      <CardHeader className="pb-2">
        <CardTitle className="text-sm font-medium text-muted-foreground">{label}</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex items-center gap-2">
          <Icon className={`size-5 ${iconClass}`} />
          <span className="text-2xl font-bold tabular-nums">{count}</span>
        </div>
      </CardContent>
    </Card>
  );
}

// ── Status badge ──────────────────────────────────────────────────────────
function StatusBadge({ analysis }: { analysis: VideoRecord }) {
  const st = analysis.status;
  if (st === "processing") {
    return (
      <Badge variant="outline" className="text-blue-600 dark:text-blue-400 border-blue-300 dark:border-blue-700 bg-blue-50 dark:bg-blue-950/30 flex items-center gap-1">
        <Loader2 className="size-3 animate-spin" />
        Processing ({analysis.progress || 0}%)
      </Badge>
    );
  }
  if (st === "pending") {
    return <Badge variant="secondary" className="text-muted-foreground">Queued</Badge>;
  }
  if (st === "failed") {
    return (
      <Badge variant="destructive" className="flex items-center gap-1">
        <AlertCircle className="size-3" />
        Failed
      </Badge>
    );
  }
  const edits = analysis.edits_detected || 0;
  if (edits > 0) {
    return (
      <Badge className="bg-red-600 hover:bg-red-700 text-white flex items-center gap-1">
        <AlertTriangle className="size-3" />
        {edits} {edits === 1 ? "Edit" : "Edits"} Detected
      </Badge>
    );
  }
  return (
    <Badge className="bg-green-600 hover:bg-green-700 text-white flex items-center gap-1">
      <CheckCircle className="size-3" />
      No edits detected
    </Badge>
  );
}

// ── Animated list item ─────────────────────────────────────────────────────
const HistoryItem = memo(function HistoryItem({
  analysis, idx, onDelete,
}: {
  analysis: VideoRecord; idx: number; onDelete: (id: number) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { threshold: 0.05 });

  const fmtSize = (bytes: number) => {
    if (!bytes) return "0 B";
    const k = 1024, i = Math.floor(Math.log(bytes) / Math.log(k));
    return `${(bytes / Math.pow(k, i)).toFixed(1)} ${["B","KB","MB","GB"][i]}`;
  };

  return (
    <div
      ref={ref}
      style={
        inView
          ? {
              animation: `slide-up-fade 250ms cubic-bezier(0.16,1,0.3,1) ${Math.min(
                idx * 30,
                300
              )}ms both`,
            }
          : {}
      }
    >
      <Card className="border-border/50 bg-card/80 backdrop-blur-sm card-elevated group">
        <CardContent className="p-5">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-4 flex-1 min-w-0">
              {/* Thumbnail placeholder */}
              <div className={`w-16 h-12 rounded-lg flex items-center justify-center flex-shrink-0 border border-border/50
                ${analysis.status === "completed" && (analysis.edits_detected || 0) > 0
                  ? "bg-red-50 dark:bg-red-950/30"
                  : analysis.status === "completed"
                    ? "bg-green-50 dark:bg-green-950/30"
                    : "bg-muted/60"
                }`}>
                <FileVideo className={`size-6 ${
                  analysis.status === "completed" && (analysis.edits_detected || 0) > 0
                    ? "text-red-500"
                    : analysis.status === "completed"
                      ? "text-green-600"
                      : "text-muted-foreground"
                }`} />
              </div>

              <div className="flex-1 min-w-0 space-y-1.5">
                <div className="flex items-start justify-between gap-2">
                  <h3 className="font-semibold text-sm truncate">{analysis.filename}</h3>
                </div>
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
                  <div className="flex items-center gap-1">
                    <Calendar className="size-3" />
                    {new Date(analysis.upload_date).toLocaleDateString()}
                  </div>
                  <span>•</span>
                  <span>{fmtSize(analysis.file_size)}</span>
                  {analysis.total_frames ? <><span>•</span><span>{analysis.total_frames} frames</span></> : null}
                  {analysis.duration ? (
                    <><span>•</span>
                    <span className="flex items-center gap-0.5">
                      <Clock className="size-3" />{analysis.duration}s
                    </span></>
                  ) : null}
                </div>
                <div className="flex items-center gap-3">
                  <StatusBadge analysis={analysis} />
                  {analysis.confidence_score != null && analysis.status === "completed" && (
                    <span className="text-xs text-muted-foreground font-mono">
                      {analysis.confidence_score.toFixed(1)}% detection score
                    </span>
                  )}
                  {analysis.status === "failed" && analysis.error_message && (
                    <span className="text-xs text-destructive truncate max-w-xs">{analysis.error_message}</span>
                  )}
                </div>
              </div>
            </div>

            {/* Actions */}
            <div className="flex items-center gap-2 flex-shrink-0">
              {analysis.status === "completed" && (
                <Button asChild variant="default" size="sm"
                  className="bg-gradient-brand text-white hover:opacity-90 transition-all active:scale-95">
                  <Link to={`/analysis/${analysis.video_id}`}>
                    <Eye className="size-3.5 mr-1.5" />
                    View
                  </Link>
                </Button>
              )}

              <AlertDialog>
                <AlertDialogTrigger asChild>
                  <Button
                    variant="ghost" size="icon"
                    className="text-muted-foreground hover:text-destructive hover:bg-destructive/10
                               transition-all duration-150 active:scale-95"
                    aria-label={`Delete analysis for ${analysis.filename}`}
                  >
                    <Trash2 className="size-4" />
                  </Button>
                </AlertDialogTrigger>
                <AlertDialogContent
                  className="border-border/50 bg-card/95 backdrop-blur-sm"
                  style={{ animation: "modal-in 200ms ease-out" }}
                >
                  <AlertDialogHeader>
                    <AlertDialogTitle>Delete Analysis?</AlertDialogTitle>
                    <AlertDialogDescription>
                      This will permanently delete the analysis and stored files for
                      &ldquo;{analysis.filename}&rdquo;. This action cannot be undone.
                    </AlertDialogDescription>
                  </AlertDialogHeader>
                  <AlertDialogFooter>
                    <AlertDialogCancel className="hover:border-primary/40 transition-all">Cancel</AlertDialogCancel>
                    <AlertDialogAction
                      onClick={() => onDelete(analysis.video_id)}
                      className="bg-destructive hover:bg-destructive/90 text-destructive-foreground transition-all active:scale-95"
                    >
                      Delete
                    </AlertDialogAction>
                  </AlertDialogFooter>
                </AlertDialogContent>
              </AlertDialog>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
});

// ── Main page ──────────────────────────────────────────────────────────────
export function HistoryPage() {
  const [analyses, setAnalyses] = useState<VideoRecord[]>([]);
  const [stats, setStats] = useState<Stats>({ total: 0, suspicious: 0, clean: 0 });
  const [searchQuery, setSearchQuery] = useState("");
  const [filterStatus, setFilterStatus] = useState("all");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => { loadAnalyses(); }, []);

  const loadAnalyses = async () => {
    setLoading(true); setError(false);
    try {
      const [videos, statsData] = await Promise.all([listVideos(), fetchStats()]);
      setAnalyses(videos); setStats(statsData);
    } catch {
      setError(true);
      toast.error("Could not connect to backend API. Is the server running?");
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await deleteVideo(id);
      toast.success("Analysis deleted successfully");
      loadAnalyses();
    } catch {
      toast.error("Failed to delete analysis");
    }
  };

  const filteredAnalyses = analyses.filter(a => {
    const matchSearch = a.filename.toLowerCase().includes(searchQuery.toLowerCase());
    const edits = a.edits_detected || 0;
    const matchFilter =
      filterStatus === "all" ||
      (filterStatus === "suspicious" && edits > 0) ||
      (filterStatus === "clean" && edits === 0) ||
      (filterStatus === "processing" && a.status === "processing");
    return matchSearch && matchFilter;
  });

  if (loading) {
    return (
      <div className="space-y-6" aria-busy="true">
        <div className="flex items-start justify-between">
          <div className="space-y-2">
            <div className="h-9 w-48 rounded-lg skeleton-shimmer" />
            <div className="h-5 w-72 rounded skeleton-shimmer" />
          </div>
        </div>
        <div className="grid md:grid-cols-3 gap-4">
          {[0,1,2].map(i => <div key={i} className="h-24 rounded-xl skeleton-shimmer" />)}
        </div>
        <div className="space-y-3">
          {[0,1,2,3].map(i => <div key={i} className="h-20 rounded-xl skeleton-shimmer" />)}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-start justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-4xl font-black tracking-tight">Analysis History</h1>
          <p className="text-muted-foreground">View and manage all your video analysis records</p>
        </div>
        <Button asChild className="bg-gradient-brand text-white hover:opacity-90 transition-all active:scale-95 flex-shrink-0">
          <Link to="/upload">
            <Upload className="size-4 mr-2" />
            New Analysis
          </Link>
        </Button>
      </div>

      {/* Error banner */}
      {error && (
        <Card className="border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 animate-slide-up-fade">
          <CardContent className="py-4 text-sm text-amber-800 dark:text-amber-200">
            Could not reach the API server at <code className="font-mono">http://localhost:4000</code>. Make sure the Express server is running.
          </CardContent>
        </Card>
      )}

      {/* Stats */}
      <div className="grid md:grid-cols-3 gap-4">
        <StatCard value={analyses.length || stats.total || 0} label="Total Analyses"
          icon={FileVideo} iconClass="text-primary" />
        <StatCard
          value={analyses.filter(a => (a.edits_detected || 0) > 0).length}
          label="Edited Videos" icon={AlertTriangle} iconClass="text-red-600 dark:text-red-400"
        />
        <StatCard
          value={analyses.filter(a => a.status === "completed" && (a.edits_detected || 0) === 0).length}
          label="No Edits Detected" icon={CheckCircle} iconClass="text-green-600 dark:text-green-400"
        />
      </div>

      {/* Search & filter */}
      <Card className="border-border/50 bg-card/80 backdrop-blur-sm shadow-sm">
        <CardContent className="p-4">
          <div className="flex flex-col sm:flex-row gap-3">
            <div className="flex-1 relative">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 size-4 text-muted-foreground" />
              <Input
                placeholder="Search by filename…"
                value={searchQuery}
                onChange={e => setSearchQuery(e.target.value)}
                className="pl-9 bg-muted/40 border-border/50 focus:border-primary/50 transition-colors"
              />
            </div>
            <Select value={filterStatus} onValueChange={setFilterStatus}>
              <SelectTrigger className="w-full sm:w-48 bg-muted/40 border-border/50 focus:border-primary/50">
                <SelectValue placeholder="Filter by status" />
              </SelectTrigger>
              <SelectContent className="border-border/50 bg-popover/95 backdrop-blur-sm">
                <SelectItem value="all">All Videos</SelectItem>
                <SelectItem value="suspicious">Edited Only</SelectItem>
                <SelectItem value="clean">No Edits Detected</SelectItem>
                <SelectItem value="processing">In Progress</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </CardContent>
      </Card>

      {/* List */}
      {filteredAnalyses.length === 0 ? (
        <Card className="border-border/50 bg-card/80 backdrop-blur-sm">
          <CardContent className="py-16">
            <div className="text-center space-y-4">
              <div className="mx-auto size-20 bg-muted rounded-full flex items-center justify-center">
                <FileVideo className="size-10 text-muted-foreground" />
              </div>
              <div className="space-y-1">
                <p className="text-lg font-semibold">No analyses found</p>
                <p className="text-sm text-muted-foreground">
                  {analyses.length === 0
                    ? "Upload a video to get started with your first analysis"
                    : "Try adjusting your search or filter criteria"}
                </p>
              </div>
              {analyses.length === 0 && (
                <Button asChild className="bg-gradient-brand text-white hover:opacity-90 active:scale-95 transition-all">
                  <Link to="/upload">
                    <Upload className="size-4 mr-2" />
                    Upload Video
                  </Link>
                </Button>
              )}
            </div>
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-3">
          <p className="text-xs text-muted-foreground px-1">
            Showing {filteredAnalyses.length} of {analyses.length} records
          </p>
          {filteredAnalyses.map((analysis, idx) => (
            <HistoryItem
              key={analysis.video_id}
              analysis={analysis}
              idx={idx}
              onDelete={handleDelete}
            />
          ))}
        </div>
      )}
    </div>
  );
}
