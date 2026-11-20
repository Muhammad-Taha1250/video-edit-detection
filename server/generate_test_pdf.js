import fs from "fs";
import path from "path";
import mysql from "mysql2/promise";
import cp from "child_process";
import { generatePdfReport } from "./pdfReport.js";

const pool = mysql.createPool({
  host: process.env.DB_HOST || "localhost",
  user: process.env.DB_USER || "root",
  password: process.env.DB_PASSWORD || "",
  database: process.env.DB_NAME || "video_edit_detection",
  waitForConnections: true,
  connectionLimit: 5,
});

async function fetchFullResultsData(videoId) {
  const [videoRows] = await pool.query(
    "SELECT * FROM videos WHERE video_id = ?",
    [videoId]
  );
  if (videoRows.length === 0) return null;
  const video = videoRows[0];

  const [resRows] = await pool.query(
    "SELECT * FROM analysis_results WHERE video_id = ? ORDER BY result_id DESC LIMIT 1",
    [videoId]
  );
  const result = resRows.length > 0 ? resRows[0] : null;

  const [segments] = await pool.query(
    "SELECT * FROM edit_segments WHERE video_id = ? ORDER BY start_frame ASC",
    [videoId]
  );

  const events = segments.map((s) => ({
    segment_id: s.segment_id,
    video_id: s.video_id,
    edit_type: s.edit_type,
    type: s.edit_type,
    start_frame: s.start_frame,
    end_frame: s.end_frame,
    start_time: s.start_time,
    end_time: s.end_time,
    confidence: s.confidence,
    evidence_z: s.evidence_z,
    extracted_frames:
      typeof s.extracted_frames === "string"
        ? JSON.parse(s.extracted_frames)
        : s.extracted_frames,
  }));

  let cadence = null;
  if (result?.cadence) {
    try {
      cadence = typeof result.cadence === "string" ? JSON.parse(result.cadence) : result.cadence;
    } catch {}
  }

  let resolution = "Not recorded";
  if (video.file_path && fs.existsSync(video.file_path)) {
    try {
      const probeOut = cp.execSync(
        `ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=x "${video.file_path}"`,
        { encoding: "utf8", timeout: 2000 }
      ).trim();
      if (probeOut && probeOut.includes("x")) resolution = probeOut;
    } catch {}
  }

  const summary = {
    video_id: video.video_id,
    filename: video.filename,
    file_size: video.file_size,
    status: video.status,
    duration: video.duration,
    fps: video.fps,
    total_frames: video.total_frames,
    resolution,
    requested_by: video.requested_by || null,
    case_ref: video.case_ref || null,
    file_sha256: video.file_sha256 || null,
    edits_detected: result?.edits_detected ?? events.length,
    confidence_score: result?.confidence_score ?? 0,
    model_name: result?.model_name || "VideoEditDetect v3",
    model_version: result?.model_version || "3.0.0",
    model_set: "final_real",
    training_data_description: "real mobile and dashcam cuts",
    analysis_date: result?.analysis_date || video.upload_date,
    upload_date: video.upload_date,
    error: video.error_message,
    cadence,
  };

  return {
    video,
    result,
    segments,
    events,
    summary,
    modelSet: "final_real",
    trainingDataDesc: "real mobile and dashcam cuts",
    cadence,
  };
}

async function run() {
  const ids = [48, 35, 49, 50];
  const outDir = path.resolve("../test_reports");
  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

  for (const id of ids) {
    const data = await fetchFullResultsData(id);
    if (!data) {
      console.error(`Video ${id} not found in DB`);
      continue;
    }
    const safeName = (data.video.filename || "video").replace(/[^a-zA-Z0-9._-]/g, "_");
    const outPdf = path.join(outDir, `VideoGuard_Report_${id}_${safeName}.pdf`);
    const stream = fs.createWriteStream(outPdf);
    await generatePdfReport(data, stream);
    console.log(`Generated: ${outPdf}`);
  }
  await pool.end();
}

run().catch((err) => {
  console.error("Error generating test report:", err);
  process.exit(1);
});
