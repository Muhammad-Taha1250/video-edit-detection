// ============================================
// API client for Video Edit Detection backend
// ============================================

export const SERVER_URL = (
  (typeof import.meta !== "undefined" && import.meta.env && import.meta.env.VITE_API_URL) ||
  "http://localhost:4000"
).replace(/\/$/, "");

export const API_BASE = `${SERVER_URL}/api`;

export function getFrameUrl(urlOrPath: string, videoId?: number | string): string {
  if (!urlOrPath) return "";
  if (urlOrPath.startsWith("http://") || urlOrPath.startsWith("https://")) {
    return urlOrPath;
  }

  let clean = urlOrPath.trim();
  if (!clean.startsWith("/")) {
    clean = `/${clean}`;
  }

  // Handle direct Flask paths: /frames/:jobId/:filename or /extracted_frames/:jobId/:filename
  // and route them through the Express proxy /api/videos/:id/frames/:job/:filename
  const framesMatch = clean.match(/^\/(?:extracted_)?frames\/([^/]+)\/(.+)$/);
  if (framesMatch) {
    const job = framesMatch[1];
    const file = framesMatch[2];
    const vId = videoId || job;
    clean = `/api/videos/${vId}/frames/${job}/${file}`;
  } else if (!clean.startsWith("/api/")) {
    if (clean.startsWith("/videos/")) {
      clean = `/api${clean}`;
    } else if (videoId) {
      const filename = clean.replace(/^\//, "");
      clean = `/api/videos/${videoId}/frames/${videoId}/${filename}`;
    }
  }

  return `${SERVER_URL}${clean}`;
}

export function getReportPdfUrl(id: string | number): string {
  return `${API_BASE}/videos/${id}/report.pdf`;
}

export interface VideoRecord {
  video_id: number;
  filename: string;
  file_size: number;
  duration: number;
  format: string;
  upload_date: string;
  status: "pending" | "processing" | "completed" | "failed" | string;
  progress?: number;
  fps?: number;
  total_frames?: number;
  error_message?: string | null;
  result_id?: number;
  edits_detected?: number;
  confidence_score?: number | null;
  analysis_date?: string;
}

export interface FrameRecord {
  frame_id: number;
  result_id: number;
  frame_number: number;
  timestamp: string;
  difference_score: number;
  is_suspicious: boolean;
}

export interface ExtractedFrameInfo {
  frame: number;
  role: string;
  filename: string;
  relative_path: string;
  url: string;
}

export interface EditEvent {
  segment_id: number;
  video_id: number;
  result_id?: number;
  edit_type: string;
  type?: string;
  reliability?: "high" | "medium" | "low";
  type_uncertain?: boolean;
  start_frame: number;
  end_frame: number;
  start_time: number;
  end_time: number;
  confidence: number;
  evidence_z?: number;
  extracted_frames?: Record<string, ExtractedFrameInfo>;
  created_at?: string;
}

export interface FlattenedFrame {
  event_id: number;
  edit_type: string;
  role: string;
  frame: number;
  url: string;
  flask_url?: string;
  relative_path?: string;
}

export interface ProbabilityPoint {
  frame: number;
  prob: number;
  time: number;
}

export interface CadenceThresholds {
  comb: number;
  peakiness: number;
  phase_contrast: number;
}

export interface CadenceResult {
  checked: boolean;
  detected: boolean;
  period_frames: number | null;
  comb: number | null;
  peakiness: number | null;
  phase_contrast: number | null;
  thresholds?: CadenceThresholds | null;
  note?: string | null;
}

export interface AnalysisSummary {
  video_id: number;
  filename: string;
  status: string;
  duration: number;
  fps: number;
  total_frames: number;
  edits_detected: number;
  confidence_score: number | null;
  model_name: string;
  model_version: string;
  model_set?: string;
  threshold_mode?: string;
  training_data_description?: string;
  analysis_date: string;
  error?: string | null;
  cadence?: CadenceResult | null;
}

export interface AnalysisResultsResponse {
  video_id: number;
  status: string;
  summary: AnalysisSummary;
  events: EditEvent[];
  frames: FlattenedFrame[];
  series: ProbabilityPoint[];
  detected_frames: FrameRecord[];
  model_set?: string;
  training_data_description?: string;
  cadence?: CadenceResult | null;
}

export interface VideoDetail {
  video: VideoRecord;
  result: {
    result_id: number;
    video_id: number;
    total_frames: number;
    edits_detected: number;
    confidence_score: number | null;
    analysis_date: string;
  } | null;
  segments?: EditEvent[];
  frames: FrameRecord[];
}

export interface Stats {
  total: number;
  suspicious: number;
  clean: number;
}

export interface VideoStatusResponse {
  video_id: number;
  status: "pending" | "processing" | "completed" | "failed";
  progress: number;
  error?: string | null;
}

export interface UploadResponse {
  video_id: number;
  id: number;
  filename: string;
  status: string;
  message: string;
}

// --------------------------------------------
// API Functions
// --------------------------------------------

export function uploadVideo(
  file: File,
  metadata?: { requested_by?: string; case_ref?: string } | ((percent: number) => void),
  onProgress?: (percent: number) => void
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    let meta: { requested_by?: string; case_ref?: string } = {};
    let progressCb = onProgress;

    if (typeof metadata === "function") {
      progressCb = metadata;
    } else if (metadata) {
      meta = metadata;
    }

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/videos/upload`);

    if (xhr.upload && progressCb) {
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          const pct = Math.round((e.loaded / e.total) * 100);
          progressCb!(pct);
        }
      };
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const data = JSON.parse(xhr.responseText);
          resolve(data);
        } catch {
          reject(new Error("Invalid response from server"));
        }
      } else {
        try {
          const errData = JSON.parse(xhr.responseText);
          reject(new Error(errData.error || `Upload failed (HTTP ${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (HTTP ${xhr.status})`));
        }
      }
    };

    xhr.onerror = () => {
      reject(new Error("Network error during file upload. Is the API server running?"));
    };

    const formData = new FormData();
    if (meta.requested_by) {
      formData.append("requested_by", meta.requested_by.trim());
    }
    if (meta.case_ref) {
      formData.append("case_ref", meta.case_ref.trim());
    }
    formData.append("video", file);
    xhr.send(formData);
  });
}

export async function getStatus(id: string | number): Promise<VideoStatusResponse> {
  const res = await fetch(`${API_BASE}/videos/${id}/status`);
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.error || `Failed to fetch status (HTTP ${res.status})`);
  }
  return res.json();
}

export async function getResults(id: string | number): Promise<AnalysisResultsResponse> {
  const res = await fetch(`${API_BASE}/videos/${id}/results`);
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.error || `Failed to fetch analysis results (HTTP ${res.status})`);
  }
  return res.json();
}

export async function deleteVideo(id: string | number): Promise<{ message: string }> {
  const res = await fetch(`${API_BASE}/videos/${id}`, { method: "DELETE" });
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.error || `Failed to delete video (HTTP ${res.status})`);
  }
  return res.json();
}

export async function listVideos(): Promise<VideoRecord[]> {
  const res = await fetch(`${API_BASE}/videos`);
  if (!res.ok) throw new Error("Failed to fetch videos");
  return res.json();
}

export async function fetchVideos(): Promise<VideoRecord[]> {
  return listVideos();
}

export async function fetchVideoDetail(id: string | number): Promise<VideoDetail> {
  const res = await fetch(`${API_BASE}/videos/${id}`);
  if (!res.ok) throw new Error("Failed to fetch video detail");
  return res.json();
}

export async function fetchStats(): Promise<Stats> {
  const res = await fetch(`${API_BASE}/stats`);
  if (!res.ok) throw new Error("Failed to fetch stats");
  return res.json();
}

export interface HealthResponse {
  status: string;
  message?: string;
  service?: string;
  features?: string[];
  started_at?: string;
}

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Failed to check health (HTTP ${res.status})`);
  return res.json();
}
