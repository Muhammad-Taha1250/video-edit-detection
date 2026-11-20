import { useState, useEffect, useRef } from "react";
import { Database, Link2, CheckCircle2, Table as TableIcon, Layers } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "../components/ui/card";
import { Badge } from "../components/ui/badge";
import { fetchVideos, fetchStats, type VideoRecord, type Stats } from "../lib/api";
import { useInView } from "../hooks/useAnimations";

interface Column { name: string; type: string; note: string; isPK?: boolean; isFK?: boolean; }
interface TableDef { name: string; icon: string; desc: string; accent: string; columns: Column[]; }

const tables: TableDef[] = [
  {
    name: "users", icon: "👤", accent: "from-indigo-500 to-indigo-600",
    desc: "Stores registered user accounts and authentication credentials",
    columns: [
      { name: "user_id",       type: "INT",          note: "Primary Key, Auto Increment",   isPK: true },
      { name: "username",      type: "VARCHAR(100)",  note: "Unique user handle" },
      { name: "email",         type: "VARCHAR(150)",  note: "Unique email address" },
      { name: "password_hash", type: "VARCHAR(255)",  note: "Password hash" },
      { name: "created_at",    type: "DATETIME",      note: "Account creation timestamp" },
    ],
  },
  {
    name: "videos", icon: "🎬", accent: "from-violet-500 to-violet-600",
    desc: "Stores uploaded video files, metadata, and background analysis status",
    columns: [
      { name: "video_id",          type: "INT",         note: "Primary Key, Auto Increment",           isPK: true },
      { name: "user_id",           type: "INT",         note: "References users.user_id",               isFK: true },
      { name: "filename",          type: "VARCHAR(255)", note: "Original uploaded file name" },
      { name: "file_size",         type: "BIGINT",      note: "File size in bytes" },
      { name: "duration",          type: "FLOAT",       note: "Video duration in seconds" },
      { name: "format",            type: "VARCHAR(10)", note: "MP4, MOV, AVI, MKV, WEBM" },
      { name: "file_path",         type: "VARCHAR(500)", note: "Server-side disk storage path" },
      { name: "fps",               type: "FLOAT",       note: "Decoded frame rate (OpenCV)" },
      { name: "total_frames",      type: "INT",         note: "Total frames in video" },
      { name: "status",            type: "ENUM",        note: "pending | processing | completed | failed" },
      { name: "progress",          type: "INT",         note: "Processing progress percentage (0–100)" },
      { name: "cut_probabilities", type: "JSON",        note: "Downsampled probability series for charting" },
      { name: "error_message",     type: "TEXT",        note: "Error explanation if analysis failed" },
      { name: "upload_date",       type: "DATETIME",    note: "Upload timestamp" },
    ],
  },
  {
    name: "analysis_results", icon: "📊", accent: "from-cyan-500 to-cyan-600",
    desc: "Stores aggregate model results and detection metrics per video",
    columns: [
      { name: "result_id",         type: "INT",   note: "Primary Key, Auto Increment", isPK: true },
      { name: "video_id",          type: "INT",   note: "References videos.video_id",  isFK: true },
      { name: "total_frames",      type: "INT",   note: "Frames analyzed by AI pipeline" },
      { name: "edits_detected",    type: "INT",   note: "Total edit segments detected" },
      { name: "confidence_score",  type: "FLOAT", note: "Aggregate model detection score percentage" },
      { name: "model_name",        type: "VARCHAR(50)",  note: "e.g. VideoEditDetect v3" },
      { name: "model_version",     type: "VARCHAR(20)",  note: "e.g. 3.0.0" },
      { name: "cut_probabilities", type: "JSON",         note: "Cached cut probability series" },
      { name: "analysis_date",     type: "DATETIME",     note: "When analysis was completed" },
    ],
  },
  {
    name: "edit_segments", icon: "✂️", accent: "from-emerald-500 to-emerald-600",
    desc: "Stores discrete edit intervals, types, and extracted junction frames (Phase 2)",
    columns: [
      { name: "segment_id",       type: "INT",         note: "Primary Key, Auto Increment",                    isPK: true },
      { name: "video_id",         type: "INT",         note: "References videos.video_id",                     isFK: true },
      { name: "result_id",        type: "INT",         note: "References analysis_results.result_id",           isFK: true },
      { name: "edit_type",        type: "VARCHAR(50)", note: "scene_cut | deletion | insertion | duplication | frame_drop" },
      { name: "start_frame",      type: "INT",         note: "Boundary start frame index" },
      { name: "end_frame",        type: "INT",         note: "Boundary end frame index" },
      { name: "start_time",       type: "FLOAT",       note: "Start timestamp in seconds" },
      { name: "end_time",         type: "FLOAT",       note: "End timestamp in seconds" },
      { name: "confidence",       type: "FLOAT",       note: "Detection score (0.0 to 1.0)" },
      { name: "evidence_z",       type: "FLOAT",       note: "Robust z-score pixel MAD evidence" },
      { name: "extracted_frames", type: "JSON",        note: "URLs & paths of before/junction/after JPGs" },
      { name: "created_at",       type: "DATETIME",    note: "Creation timestamp" },
    ],
  },
  {
    name: "detected_frames", icon: "🖼️", accent: "from-rose-500 to-rose-600",
    desc: "Stores per-frame anomaly flags for backward compatibility",
    columns: [
      { name: "frame_id",         type: "INT",         note: "Primary Key, Auto Increment", isPK: true },
      { name: "result_id",        type: "INT",         note: "References analysis_results.result_id", isFK: true },
      { name: "frame_number",     type: "INT",         note: "Frame index in video" },
      { name: "timestamp",        type: "VARCHAR(20)", note: "e.g. 00:01:07" },
      { name: "difference_score", type: "FLOAT",       note: "Detection score (0.0 to 1.0)" },
      { name: "is_suspicious",    type: "BOOLEAN",     note: "True if flagged as suspicious" },
    ],
  },
];

const relationships = [
  { from: "users",            to: "videos",           type: "One-to-Many" },
  { from: "videos",           to: "analysis_results", type: "One-to-One" },
  { from: "videos",           to: "edit_segments",    type: "One-to-Many" },
  { from: "analysis_results", to: "detected_frames",  type: "One-to-Many" },
];

// ── Animated table card ────────────────────────────────────────────────────
function TableCard({ table, idx }: { table: TableDef; idx: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { threshold: 0.05 });

  return (
    <div
      ref={ref}
      style={
        inView
          ? {
              animation: `slide-up-fade 250ms cubic-bezier(0.16,1,0.3,1) ${Math.min((idx % 4) * 40, 400)}ms both`,
            }
          : {}
      }
    >
      <Card className="overflow-hidden border-border/50 shadow-sm bg-card/80 backdrop-blur-sm
                       card-elevated flex flex-col h-full">
        <CardHeader className={`bg-gradient-to-br ${table.accent} text-white rounded-t-xl pb-4`}>
          <div className="flex items-center gap-3">
            <span className="text-2xl" role="img" aria-label={table.name}>{table.icon}</span>
            <div>
              <CardTitle className="font-mono text-white text-base">{table.name}</CardTitle>
              <CardDescription className="text-white/80 text-xs mt-0.5">{table.desc}</CardDescription>
            </div>
          </div>
        </CardHeader>
        <CardContent className="p-0 flex-1">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-muted/50 border-b border-border/40 text-muted-foreground">
                <tr>
                  <th className="py-2.5 px-3 text-left font-semibold">Column</th>
                  <th className="py-2.5 px-3 text-left font-semibold">Type</th>
                  <th className="py-2.5 px-3 text-left font-semibold">Description</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/30">
                {table.columns.map(col => (
                  <tr key={col.name} className="hover:bg-muted/30 transition-colors duration-100">
                    <td className="py-2 px-3 font-mono font-semibold text-foreground/80">
                      <div className="flex items-center gap-1.5">
                        {col.name}
                        {col.isPK && (
                          <Badge variant="outline" className="text-[10px] py-0 px-1 text-primary border-primary/30">PK</Badge>
                        )}
                        {col.isFK && (
                          <Badge variant="outline" className="text-[10px] py-0 px-1 text-violet-600 dark:text-violet-400 border-violet-300 dark:border-violet-700">FK</Badge>
                        )}
                      </div>
                    </td>
                    <td className="py-2 px-3 font-mono text-muted-foreground">{col.type}</td>
                    <td className="py-2 px-3 text-muted-foreground/80">{col.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

// ── Main page ──────────────────────────────────────────────────────────────
export function DatabasePage() {
  const [videoCount, setVideoCount] = useState<number | null>(null);
  const [stats, setStats]           = useState<Stats | null>(null);
  const [isConnected, setIsConnected] = useState(true);

  useEffect(() => {
    Promise.all([fetchVideos(), fetchStats()])
      .then(([vList, st]) => { setVideoCount(vList.length); setStats(st); setIsConnected(true); })
      .catch(() => setIsConnected(false));
  }, []);

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="space-y-3 animate-slide-up-fade" style={{ animationDuration: "180ms" }}>
        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex items-center gap-2 bg-primary/10 border border-primary/20 rounded-full px-3 py-1">
            <Database className="size-3.5 text-primary" />
            <span className="text-xs font-medium text-primary">MySQL Relational Schema (video_edit_detection)</span>
          </div>
          <Badge
            variant="outline"
            className={isConnected
              ? "text-green-700 dark:text-green-400 border-green-300 dark:border-green-700 bg-green-50 dark:bg-green-950/30"
              : "text-amber-700 dark:text-amber-400 border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30"}
          >
            <CheckCircle2 className="size-3 mr-1" />
            {isConnected ? "Database Connected" : "Connection Check Failed"}
          </Badge>
        </div>
        <h2 className="text-3xl font-black tracking-tight">Database Schema &amp; Architecture</h2>
        <p className="text-muted-foreground text-sm max-w-2xl">
          Relational schema and tables powering video ingestion, model inference results, and junction frame storage.
        </p>
      </div>

      {/* Live record counts */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: "Registered Videos",   value: videoCount !== null ? videoCount : "—", icon: TableIcon, cls: "text-violet-500" },
          { label: "Edited Clips Flagged", value: stats ? stats.suspicious : "—",          icon: Layers,    cls: "text-red-600 dark:text-red-400" },
          { label: "No Edits Detected",    value: stats ? stats.clean : "—",               icon: CheckCircle2, cls: "text-green-600 dark:text-green-400" },
          { label: "Schema Version",        value: "002_phase2",                            icon: Database,  cls: "text-primary" },
        ].map((s, i) => {
          const Icon = s.icon;
          return (
            <Card key={s.label}
              className="border-border/50 bg-card/80 backdrop-blur-sm card-elevated"
              style={{ animation: `slide-up-fade 180ms ease-out ${Math.min(i * 40, 400)}ms both` }}>
              <CardContent className="p-4 flex items-center justify-between">
                <div>
                  <p className="text-xs text-muted-foreground">{s.label}</p>
                  <p className={`text-2xl font-bold font-mono mt-1 ${
                    typeof s.value === "number" && s.value > 0 && s.label.includes("Edited") ? "text-red-600 dark:text-red-400" :
                    typeof s.value === "number" && s.value > 0 && s.label.includes("No Edits") ? "text-green-600 dark:text-green-400" : ""
                  }`}>{s.value}</p>
                </div>
                <Icon className={`size-6 ${s.cls}`} />
              </CardContent>
            </Card>
          );
        })}
      </div>

      {/* Relationships */}
      <Card className="border-border/50 bg-card/80 backdrop-blur-sm shadow-sm animate-slide-up-fade"
        style={{ animationDuration: "180ms", animationDelay: "80ms" }}>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-sm font-semibold">
            <Link2 className="size-4 text-primary" />
            Foreign Key Table Relationships
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap gap-3">
            {relationships.map((r, i) => (
              <div key={i}
                className="flex items-center gap-2 bg-muted/50 border border-border/40 rounded-xl px-3 py-2 text-sm">
                <span className="font-mono font-semibold text-primary">{r.from}</span>
                <span className="text-muted-foreground">→</span>
                <span className="font-mono font-semibold text-primary">{r.to}</span>
                <Badge variant="secondary" className="text-xs">{r.type}</Badge>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Tables grid */}
      <div className="grid md:grid-cols-2 gap-6">
        {tables.map((table, idx) => (
          <TableCard key={table.name} table={table} idx={idx} />
        ))}
      </div>
    </div>
  );
}
