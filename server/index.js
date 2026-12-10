// ============================================
// Video Edit Detection - Express API Server
// ============================================
import express from "express";
import cors from "cors";
import mysql from "mysql2/promise";
import multer from "multer";
import axios from "axios";
import path from "path";
import fs from "fs";
import crypto from "crypto";
import cp from "child_process";
import { Writable } from "stream";
import dotenv from "dotenv";
import { generatePdfReport } from "./pdfReport.js";

dotenv.config();

const SERVER_STARTED_AT = new Date().toISOString();

process.on("uncaughtException", (err) => console.error("Uncaught exception:", err));
process.on("unhandledRejection", (err) => console.error("Unhandled rejection:", err));
process.on("exit", (code) => console.log("Express process exiting with code:", code));
process.on("SIGTERM", () => console.log("Express received SIGTERM"));
process.on("SIGHUP", () => console.log("Express received SIGHUP"));
process.on("SIGINT", () => console.log("Express received SIGINT"));

const app = express();
const allowedOrigins = (process.env.CORS_ORIGIN || "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);
app.use(
  cors({
    origin: allowedOrigins.length > 0 ? allowedOrigins : "*",
  })
);
app.use(express.json());

const PORT = process.env.PORT || 4000;
const FLASK_URL = (process.env.AI_SERVICE_URL || "http://127.0.0.1:5001").replace(/\/$/, "");
const IS_REMOTE_AI = !/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/i.test(FLASK_URL);

// Ensure uploads directory exists
const UPLOADS_DIR = path.resolve("uploads");
if (!fs.existsSync(UPLOADS_DIR)) {
  fs.mkdirSync(UPLOADS_DIR, { recursive: true });
}

// MySQL connection pool (supports hosted DB port & TLS via DB_PORT / DB_SSL)
const pool = mysql.createPool({
  host: process.env.DB_HOST || "localhost",
  port: Number(process.env.DB_PORT || 3306),
  user: process.env.DB_USER || "root",
  password: process.env.DB_PASSWORD || "",
  database: process.env.DB_NAME || "video_edit_detection",
  ...(process.env.DB_SSL === "true" ? { ssl: { rejectUnauthorized: false } } : {}),
  waitForConnections: true,
  connectionLimit: 10,
});

// Auto-run Migration 003: ensure nullable evidence_z column exists in edit_segments
(async function ensureEvidenceZColumn() {
  try {
    const [cols] = await pool.query(`
      SELECT COLUMN_NAME 
      FROM INFORMATION_SCHEMA.COLUMNS 
      WHERE TABLE_SCHEMA = DATABASE() 
        AND TABLE_NAME = 'edit_segments' 
        AND COLUMN_NAME = 'evidence_z'
    `);
    if (cols.length === 0) {
      console.log("[Migration 003] Adding nullable evidence_z column to edit_segments...");
      await pool.query("ALTER TABLE edit_segments ADD COLUMN evidence_z FLOAT NULL DEFAULT NULL");
      console.log("[Migration 003] Column evidence_z added successfully.");
    }
  } catch (err) {
    console.warn("[Migration 003] Notice checking/adding evidence_z column:", err.message);
  }
})();

// Auto-run Migration 004: ensure nullable cadence JSON column exists in analysis_results
(async function ensureCadenceColumn() {
  try {
    const [cols] = await pool.query(`
      SELECT COLUMN_NAME 
      FROM INFORMATION_SCHEMA.COLUMNS 
      WHERE TABLE_SCHEMA = DATABASE() 
        AND TABLE_NAME = 'analysis_results' 
        AND COLUMN_NAME = 'cadence'
    `);
    if (cols.length === 0) {
      console.log("[Migration 004] Adding nullable cadence column to analysis_results...");
      await pool.query("ALTER TABLE analysis_results ADD COLUMN cadence JSON NULL DEFAULT NULL");
      console.log("[Migration 004] Column cadence added successfully.");
    }
  } catch (err) {
    console.warn("[Migration 004] Notice checking/adding cadence column:", err.message);
  }
})();

// Auto-run Migration 005: ensure nullable requested_by, case_ref, file_sha256 columns exist in videos
(async function ensureReportFieldsColumns() {
  try {
    const [cols] = await pool.query(`
      SELECT COLUMN_NAME 
      FROM INFORMATION_SCHEMA.COLUMNS 
      WHERE TABLE_SCHEMA = DATABASE() 
        AND TABLE_NAME = 'videos' 
        AND COLUMN_NAME IN ('requested_by', 'case_ref', 'file_sha256')
    `);
    const existing = new Set(cols.map((c) => c.COLUMN_NAME));
    if (!existing.has("requested_by")) {
      console.log("[Migration 005] Adding requested_by column to videos...");
      await pool.query("ALTER TABLE videos ADD COLUMN requested_by VARCHAR(255) NULL DEFAULT NULL");
      console.log("[Migration 005] Column requested_by added successfully.");
    }
    if (!existing.has("case_ref")) {
      console.log("[Migration 005] Adding case_ref column to videos...");
      await pool.query("ALTER TABLE videos ADD COLUMN case_ref VARCHAR(255) NULL DEFAULT NULL");
      console.log("[Migration 005] Column case_ref added successfully.");
    }
    if (!existing.has("file_sha256")) {
      console.log("[Migration 005] Adding file_sha256 column to videos...");
      await pool.query("ALTER TABLE videos ADD COLUMN file_sha256 VARCHAR(64) NULL DEFAULT NULL");
      console.log("[Migration 005] Column file_sha256 added successfully.");
    }
  } catch (err) {
    console.warn("[Migration 005] Notice checking/adding report fields columns:", err.message);
  }
})();

// Auto-run Migration 006: ensure created_at on videos, model_set and training_data_description on analysis_results
(async function ensureModelAndTimeColumns() {
  try {
    const [vidCols] = await pool.query(`
      SELECT COLUMN_NAME 
      FROM INFORMATION_SCHEMA.COLUMNS 
      WHERE TABLE_SCHEMA = DATABASE() 
        AND TABLE_NAME = 'videos' 
        AND COLUMN_NAME = 'created_at'
    `);
    if (vidCols.length === 0) {
      console.log("[Migration 006] Adding created_at column to videos...");
      await pool.query("ALTER TABLE videos ADD COLUMN created_at DATETIME NULL DEFAULT CURRENT_TIMESTAMP");
      console.log("[Migration 006] Column created_at added successfully.");
    }
    await pool.query("UPDATE videos SET created_at = upload_date WHERE created_at IS NULL AND upload_date IS NOT NULL");

    const [resCols] = await pool.query(`
      SELECT COLUMN_NAME 
      FROM INFORMATION_SCHEMA.COLUMNS 
      WHERE TABLE_SCHEMA = DATABASE() 
        AND TABLE_NAME = 'analysis_results' 
        AND COLUMN_NAME IN ('model_set', 'training_data_description')
    `);
    const existing = new Set(resCols.map((c) => c.COLUMN_NAME));
    if (!existing.has("model_set")) {
      console.log("[Migration 006] Adding model_set column to analysis_results...");
      await pool.query("ALTER TABLE analysis_results ADD COLUMN model_set VARCHAR(50) NULL DEFAULT NULL");
      console.log("[Migration 006] Column model_set added successfully.");
    }
    if (!existing.has("training_data_description")) {
      console.log("[Migration 006] Adding training_data_description column to analysis_results...");
      await pool.query("ALTER TABLE analysis_results ADD COLUMN training_data_description TEXT NULL DEFAULT NULL");
      console.log("[Migration 006] Column training_data_description added successfully.");
    }
    await pool.query("ALTER TABLE analysis_results MODIFY COLUMN model_name VARCHAR(100) NULL DEFAULT 'VideoEditDetect v3'");
  } catch (err) {
    console.warn("[Migration 006] Notice checking/adding model & time columns:", err.message);
  }
})();

// Configure Multer storage and file filter
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, UPLOADS_DIR);
  },
  filename: (req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    const unique = `${Date.now()}-${Math.random().toString(36).substring(2, 9)}${ext}`;
    cb(null, unique);
  },
});

const ALLOWED_EXTS = new Set([".mp4", ".mov", ".avi", ".mkv", ".webm"]);

const fileFilter = (req, file, cb) => {
  const ext = path.extname(file.originalname).toLowerCase();
  if (ALLOWED_EXTS.has(ext)) {
    cb(null, true);
  } else {
    cb(new Error(`Invalid file type (${ext}). Only mp4, mov, avi, mkv, webm are supported.`));
  }
};

const upload = multer({
  storage,
  limits: { fileSize: 500 * 1024 * 1024 }, // 500MB
  fileFilter,
});

// ==========================================================
// BACKGROUND ANALYSIS WORKER & POLLER
// ==========================================================

async function startAnalysisJob(videoId, filePath) {
  const absolutePath = path.resolve(filePath);
  console.log(`[Job ${videoId}] Starting AI analysis for: ${absolutePath}`);

  try {
    await pool.query(
      "UPDATE videos SET status = 'processing', progress = 5, error_message = NULL WHERE video_id = ?",
      [videoId]
    );

    // Call Flask POST /analyze (multipart upload for remote Render AI service; local path JSON for co-located AI)
    let analyzeData;
    if (IS_REMOTE_AI) {
      const fileBuf = await fs.promises.readFile(absolutePath);
      const form = new FormData();
      form.append("video", new Blob([fileBuf]), path.basename(absolutePath));
      form.append("job_id", String(videoId));
      const fetchResp = await fetch(`${FLASK_URL}/analyze`, {
        method: "POST",
        body: form,
        signal: AbortSignal.timeout(90000),
      });
      analyzeData = await fetchResp.json().catch(() => ({}));
      if (!fetchResp.ok) {
        throw new Error(analyzeData?.error || `AI service returned HTTP ${fetchResp.status}`);
      }
    } else {
      const analyzeResp = await axios.post(
        `${FLASK_URL}/analyze`,
        {
          video_path: absolutePath,
          job_id: String(videoId),
        },
        { timeout: 15000 }
      );
      analyzeData = analyzeResp.data;
    }

    console.log(`[Job ${videoId}] Flask analysis initiated:`, analyzeData);

    // Start background poller
    pollJobStatus(videoId);
  } catch (err) {
    const errorMsg =
      err.code === "ECONNREFUSED"
        ? `AI Service (Flask) is offline at ${FLASK_URL}. Please start the Flask service on port 5001.`
        : err.response?.data?.error || err.message || "Failed to start AI analysis";

    console.error(`[Job ${videoId}] Error initiating analysis:`, errorMsg);

    try {
      await pool.query(
        "UPDATE videos SET status = 'failed', progress = 0, error_message = ? WHERE video_id = ?",
        [errorMsg, videoId]
      );
    } catch (dbErr) {
      console.error(`[Job ${videoId}] Database update failed:`, dbErr);
    }
  }
}

function pollJobStatus(videoId) {
  const maxAttempts = 600; // 10 minutes max
  let attempts = 0;

  const intervalId = setInterval(async () => {
    attempts++;
    if (attempts > maxAttempts) {
      clearInterval(intervalId);
      console.error(`[Job ${videoId}] Polling timed out`);
      await pool
        .query(
          "UPDATE videos SET status = 'failed', error_message = 'Analysis timed out after 10 minutes' WHERE video_id = ?",
          [videoId]
        )
        .catch(() => {});
      return;
    }

    try {
      const resp = await axios.get(`${FLASK_URL}/jobs/${videoId}`, { timeout: 10000 });
      const jobData = resp.data;

      if (!jobData) return;

      if (jobData.status === "processing") {
        const progress = typeof jobData.progress === "number" ? jobData.progress : 15;
        await pool.query(
          "UPDATE videos SET status = 'processing', progress = ? WHERE video_id = ?",
          [progress, videoId]
        );
      } else if (jobData.status === "completed") {
        clearInterval(intervalId);
        console.log(`[Job ${videoId}] Analysis completed in AI Service. Writing results to DB...`);
        await saveCompletedJobResults(videoId, jobData.result);
      } else if (jobData.status === "failed") {
        clearInterval(intervalId);
        const errMsg = jobData.error || "Analysis failed in AI Service";
        console.error(`[Job ${videoId}] Analysis reported failure:`, errMsg);
        await pool.query(
          "UPDATE videos SET status = 'failed', progress = 0, error_message = ? WHERE video_id = ?",
          [errMsg, videoId]
        );
      }
    } catch (pollErr) {
      const errMsg =
        pollErr.code === "ECONNREFUSED"
          ? "AI Service connection lost during polling"
          : pollErr.message || "Polling error";
      console.error(`[Job ${videoId}] Polling error:`, errMsg);

      if (pollErr.code === "ECONNREFUSED" || (attempts >= 5 && pollErr.response?.status === 404)) {
        clearInterval(intervalId);
        await pool
          .query(
            "UPDATE videos SET status = 'failed', error_message = ? WHERE video_id = ?",
            [errMsg, videoId]
          )
          .catch(() => {});
      }
    }
  }, 500);
}

// Cache for active model metadata passed from Flask analysis results
const jobModelMeta = new Map();

// Per-analysis sidecar (threshold mode + Stage 1/2 candidate list) so reports survive server restarts
const ANALYSIS_META_DIR = path.resolve("analysis_meta");
function writeAnalysisSidecar(videoId, result) {
  try {
    fs.mkdirSync(ANALYSIS_META_DIR, { recursive: true });
    fs.writeFileSync(
      path.join(ANALYSIS_META_DIR, `${String(videoId)}.json`),
      JSON.stringify({
        threshold_mode: result.threshold_mode || null,
        thresholds: result.thresholds || null,
        candidates: Array.isArray(result.candidates) ? result.candidates : null,
        reliability: Array.isArray(result.events) ? result.events.map((e) => e.reliability || null) : [],
      })
    );
  } catch (e) {
    console.warn("[analysis_meta] could not write sidecar:", e.message);
  }
}
function readAnalysisSidecar(videoId) {
  try {
    return JSON.parse(fs.readFileSync(path.join(ANALYSIS_META_DIR, `${String(videoId)}.json`), "utf8"));
  } catch {
    return null;
  }
}

async function saveCompletedJobResults(videoId, result) {
  if (!result) return;
  writeAnalysisSidecar(videoId, result);
  if (result.model_set || result.training_data_description || result.threshold_mode) {
    jobModelMeta.set(String(videoId), {
      model_set: result.model_set,
      training_data_description: result.training_data_description,
      threshold_mode: result.threshold_mode || null,
    });
  }
  const conn = await pool.getConnection();
  try {
    await conn.beginTransaction();

    const fps = result.fps || 30.0;
    const totalFrames = result.total_frames || 0;
    const duration = result.duration || 0;
    const events = Array.isArray(result.events) ? result.events : [];
    const cutProbs = Array.isArray(result.cut_probabilities) ? result.cut_probabilities : [];

    // 1. Update videos table
    await conn.query(
      `UPDATE videos 
       SET status = 'completed', progress = 100, fps = ?, total_frames = ?, duration = ?, cut_probabilities = ?, error_message = NULL
       WHERE video_id = ?`,
      [fps, totalFrames, duration, JSON.stringify(cutProbs), videoId]
    );

    // 2. Average confidence score (0-100); NULL when no edit was found (R4: no fake 95% for "authentic")
    let avgConfidence = null;
    if (events.length > 0) {
      const sum = events.reduce((acc, ev) => acc + (ev.confidence || 0), 0);
      avgConfidence = Math.round((sum / events.length) * 1000) / 10;
    }

    // 3. Upsert analysis_results
    const cadenceJson = result.cadence ? JSON.stringify(result.cadence) : null;
    const modelName = String(result.model_name || "VideoEditDetect v3").substring(0, 100);
    const modelVersion = String(result.model_version || "3.0.0").substring(0, 20);
    const modelSet = result.model_set ? String(result.model_set).substring(0, 50) : null;
    const trainingDesc = result.training_data_description || null;

    const [existingRes] = await conn.query(
      "SELECT result_id FROM analysis_results WHERE video_id = ?",
      [videoId]
    );
    let resultId;
    if (existingRes.length > 0) {
      resultId = existingRes[0].result_id;
      await conn.query(
        `UPDATE analysis_results 
         SET total_frames = ?, edits_detected = ?, confidence_score = ?, model_name = ?, model_version = ?, cut_probabilities = ?, cadence = ?, model_set = ?, training_data_description = ?, analysis_date = NOW()
         WHERE result_id = ?`,
        [totalFrames, events.length, avgConfidence, modelName, modelVersion, JSON.stringify(cutProbs), cadenceJson, modelSet, trainingDesc, resultId]
      );
    } else {
      const [insRes] = await conn.query(
        `INSERT INTO analysis_results (video_id, total_frames, edits_detected, confidence_score, model_name, model_version, cut_probabilities, cadence, model_set, training_data_description, analysis_date)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NOW())`,
        [videoId, totalFrames, events.length, avgConfidence, modelName, modelVersion, JSON.stringify(cutProbs), cadenceJson, modelSet, trainingDesc]
      );
      resultId = insRes.insertId;
    }

    // 4. Clear previous segments and detected_frames
    await conn.query("DELETE FROM edit_segments WHERE video_id = ?", [videoId]);
    await conn.query("DELETE FROM detected_frames WHERE result_id = ?", [resultId]);

    // 5. Insert edit_segments & detected_frames
    for (const ev of events) {
      const eType = ev.type || ev.edit_type || "cut";
      const sFrame = ev.start_frame || 0;
      const eFrame = ev.end_frame || sFrame;
      const sTime = ev.start_time !== undefined ? ev.start_time : sFrame / fps;
      const eTime = ev.end_time !== undefined ? ev.end_time : eFrame / fps;
      const conf = ev.confidence || 0.0;
      const evidenceZ = ev.evidence_z !== undefined && ev.evidence_z !== null ? Number(ev.evidence_z) : null;
      const framesObj = ev.extracted_frames || {};

      await conn.query(
        `INSERT INTO edit_segments (video_id, result_id, edit_type, start_frame, end_frame, start_time, end_time, confidence, evidence_z, extracted_frames)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [videoId, resultId, eType, sFrame, eFrame, sTime, eTime, conf, evidenceZ, JSON.stringify(framesObj)]
      );

      const mm = Math.floor(sTime / 60)
        .toString()
        .padStart(2, "0");
      const ss = Math.floor(sTime % 60)
        .toString()
        .padStart(2, "0");
      const timeStr = `00:${mm}:${ss}`;

      await conn.query(
        `INSERT INTO detected_frames (result_id, frame_number, timestamp, difference_score, is_suspicious)
         VALUES (?, ?, ?, ?, TRUE)`,
        [resultId, sFrame, timeStr, conf]
      );
    }

    await conn.commit();
    console.log(`[Job ${videoId}] Stored ${events.length} edit_segments successfully.`);
  } catch (err) {
    await conn.rollback();
    console.error(`[Job ${videoId}] Failed saving completed analysis results:`, err);
  } finally {
    conn.release();
  }
}

// ==========================================================
// ROUTES
// ==========================================================

// ---------- Health check ----------
app.get("/api/health", (req, res) => {
  res.json({
    status: "ok",
    message: "API is running",
    service: "express-gateway",
    features: ["results", "report_pdf"],
    started_at: SERVER_STARTED_AT,
  });
});

// ---------- POST: upload video file & start analysis ----------
app.post("/api/videos/upload", (req, res) => {
  const uploadSingle = upload.fields([
    { name: "video", maxCount: 1 },
    { name: "file", maxCount: 1 },
  ]);

  uploadSingle(req, res, async (err) => {
    if (err instanceof multer.MulterError) {
      if (err.code === "LIMIT_FILE_SIZE") {
        return res.status(400).json({ error: "File exceeds maximum size limit of 500MB" });
      }
      return res.status(400).json({ error: `Upload error: ${err.message}` });
    } else if (err) {
      return res.status(400).json({ error: err.message });
    }

    const file =
      (req.files?.video && req.files.video[0]) || (req.files?.file && req.files.file[0]);

    if (!file) {
      return res.status(400).json({
        error: "No video file provided. Please upload a file under field 'video'.",
      });
    }

    try {
      // 1. Validate requested_by (required: 2-80 characters, no HTML)
      const requestedByRaw = req.body?.requested_by;
      const requestedBy = typeof requestedByRaw === "string" ? requestedByRaw.trim() : "";
      if (!requestedBy) {
        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
        return res.status(400).json({ error: "Requested by (full name) is required." });
      }
      if (requestedBy.length < 2 || requestedBy.length > 80) {
        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
        return res.status(400).json({ error: "Requested by must be between 2 and 80 characters." });
      }
      if (/<[a-z][\s\S]*>/i.test(requestedBy) || /[<>]/.test(requestedBy)) {
        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
        return res.status(400).json({ error: "Requested by cannot contain HTML tags." });
      }

      // 2. Validate case_ref (optional: 2-80 characters if present, no HTML)
      const caseRefRaw = req.body?.case_ref;
      let caseRef = typeof caseRefRaw === "string" ? caseRefRaw.trim() : null;
      if (caseRef) {
        if (caseRef.length < 2 || caseRef.length > 80) {
          if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
          return res.status(400).json({ error: "Case reference must be between 2 and 80 characters." });
        }
        if (/<[a-z][\s\S]*>/i.test(caseRef) || /[<>]/.test(caseRef)) {
          if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
          return res.status(400).json({ error: "Case reference cannot contain HTML tags." });
        }
      } else {
        caseRef = null;
      }

      // 3. Compute SHA-256 hash of the saved file
      const fileSha256 = await new Promise((resolve, reject) => {
        const hash = crypto.createHash("sha256");
        const stream = fs.createReadStream(file.path);
        stream.on("data", (chunk) => hash.update(chunk));
        stream.on("end", () => resolve(hash.digest("hex")));
        stream.on("error", reject);
      });

      const ext = path.extname(file.originalname).replace(".", "").toUpperCase();
      const [insertResult] = await pool.query(
        `INSERT INTO videos (user_id, filename, file_size, format, file_path, status, progress, requested_by, case_ref, file_sha256, created_at, upload_date)
         VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?, NOW(), NOW())`,
        [1, file.originalname, file.size, ext, file.path, requestedBy, caseRef, fileSha256]
      );
      const videoId = insertResult.insertId;

      // Kick off background analysis job
      startAnalysisJob(videoId, file.path);

      res.status(201).json({
        video_id: videoId,
        id: videoId,
        filename: file.originalname,
        status: "pending",
        requested_by: requestedBy,
        case_ref: caseRef,
        file_sha256: fileSha256,
        message: "Video uploaded successfully. Analysis queued.",
      });
    } catch (dbErr) {
      console.error("DB error during upload:", dbErr);
      res.status(500).json({ error: "Failed to record uploaded video in database" });
    }
  });
});

// ---------- GET: poll video analysis status ----------
app.get("/api/videos/:id/status", async (req, res) => {
  try {
    const { id } = req.params;
    const [[video]] = await pool.query(
      "SELECT video_id, status, progress, error_message FROM videos WHERE video_id = ?",
      [id]
    );
    if (!video) {
      return res.status(404).json({ error: `Video with ID ${id} not found` });
    }
    res.json({
      video_id: video.video_id,
      status: video.status,
      progress: video.progress,
      error: video.error_message,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to fetch video status" });
  }
});

// Helper: fetch full analysis results data (used by /results and /report.pdf)
async function fetchFullResultsData(id) {
  const [[video]] = await pool.query("SELECT * FROM videos WHERE video_id = ?", [id]);
  if (!video) return null;

  const [[result]] = await pool.query(
    "SELECT * FROM analysis_results WHERE video_id = ?",
    [id]
  );

  const [segments] = await pool.query(
    "SELECT * FROM edit_segments WHERE video_id = ? ORDER BY start_frame ASC",
    [id]
  );

  const [detectedFrames] = result
    ? await pool.query(
        "SELECT * FROM detected_frames WHERE result_id = ? ORDER BY frame_number ASC",
        [result.result_id]
      )
    : [[]];

  const events = segments.map((s) => ({
    ...s,
    evidence_z: s.evidence_z !== null && s.evidence_z !== undefined ? Number(s.evidence_z) : null,
    extracted_frames:
      typeof s.extracted_frames === "string" ? JSON.parse(s.extracted_frames) : s.extracted_frames,
  }));

  let series = [];
  if (video.cut_probabilities) {
    series =
      typeof video.cut_probabilities === "string"
        ? JSON.parse(video.cut_probabilities)
        : video.cut_probabilities;
  } else if (result?.cut_probabilities) {
    series =
      typeof result.cut_probabilities === "string"
        ? JSON.parse(result.cut_probabilities)
        : result.cut_probabilities;
  }

  const frames = [];
  events.forEach((ev) => {
    if (ev.extracted_frames) {
      Object.entries(ev.extracted_frames).forEach(([role, fInfo]) => {
        frames.push({
          event_id: ev.segment_id,
          edit_type: ev.edit_type,
          role,
          frame: fInfo.frame,
          url: `/api/videos/${id}/frames/${id}/${fInfo.filename}`,
          flask_url: fInfo.url,
          relative_path: fInfo.relative_path,
        });
      });
    }
  });

  // Model metadata stored WITH THAT ANALYSIS in analysis_results.
  // Never infer from active model card or Flask /health. If missing, null -> report prints "Not recorded".
  const modelSet = result?.model_set || null;
  const trainingDataDesc = result?.training_data_description || null;
  const modelName = result?.model_name || null;
  const modelVersion = result?.model_version || null;

  let cadence = null;
  if (result?.cadence) {
    try {
      cadence = typeof result.cadence === "string" ? JSON.parse(result.cadence) : result.cadence;
    } catch (e) {
      cadence = null;
    }
  }

  // Probe resolution from file if present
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

  const sidecar = readAnalysisSidecar(id);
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
    confidence_score: events.length > 0 ? (result?.confidence_score ?? null) : null,
    reliability: events.length > 0 ? (sidecar?.reliability?.[0] ?? null) : "n/a",
    message: events.length === 0 ? "No edit found at the current sensitivity" : null,
    model_name: modelName,
    model_version: modelVersion,
    model_set: modelSet,
    threshold_mode: jobModelMeta.get(String(id))?.threshold_mode || sidecar?.threshold_mode || (modelSet === "v5_twostage" ? "balanced" : null),
    training_data_description: trainingDataDesc,
    created_at: video.created_at || video.upload_date || null,
    upload_date: video.upload_date,
    analysis_date: result?.analysis_date || null,
    error: video.error_message,
    cadence,
  };

  return {
    video,
    result,
    segments,
    events,
    frames,
    series,
    detectedFrames,
    summary,
    modelSet,
    trainingDataDesc,
    cadence,
    candidates: sidecar?.candidates ?? null,
  };
}

// ---------- GET: fetch full analysis results (events, frames, series, summary) ----------
app.get("/api/videos/:id/results", async (req, res) => {
  try {
    const { id } = req.params;
    const fullData = await fetchFullResultsData(id);
    if (!fullData) {
      return res.status(404).json({ error: `Video with ID ${id} not found` });
    }

    res.json({
      video_id: Number(id),
      status: fullData.video.status,
      summary: fullData.summary,
      events: fullData.events,
      frames: fullData.frames,
      series: fullData.series,
      detected_frames: fullData.detectedFrames,
      model_set: fullData.modelSet,
      training_data_description: fullData.trainingDataDesc,
      cadence: fullData.cadence,
      candidates: fullData.candidates,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to fetch video results" });
  }
});

// ---------- GET: stream downloadable PDF forensic report ----------
app.get("/api/videos/:id/report.pdf", async (req, res) => {
  const { id } = req.params;
  try {
    const [[video]] = await pool.query("SELECT * FROM videos WHERE video_id = ?", [id]);
    if (!video) {
      const err = new Error(`Video with ID ${id} not found`);
      console.error(err.stack);
      return res.status(404).json({ error: "Video not found", reason: err.message });
    }

    if (video.status !== "completed") {
      const err = new Error(`Analysis for video ${id} is not completed (current status: ${video.status})`);
      console.error(err.stack);
      return res.status(400).json({ error: "Analysis not completed", reason: err.message });
    }

    const [[result]] = await pool.query(
      "SELECT * FROM analysis_results WHERE video_id = ?",
      [id]
    );
    if (!result) {
      const err = new Error(`No analysis_results row found for video ${id}`);
      console.error(err.stack);
      return res.status(404).json({ error: "No results row", reason: err.message });
    }

    const fullData = await fetchFullResultsData(id);

    // Buffer PDF output so that any PDFKit errors return JSON before headers are sent
    const chunks = [];
    const bufferStream = new Writable({
      write(chunk, encoding, callback) {
        chunks.push(chunk);
        callback();
      },
    });

    try {
      await generatePdfReport(fullData, bufferStream);
    } catch (pdfErr) {
      console.error(`PDFKit generation error for video ${id}:`, pdfErr?.stack || pdfErr);
      return res.status(500).json({
        error: "PDF generation failed",
        reason: pdfErr?.message || "pdfkit error",
      });
    }

    const pdfBuffer = Buffer.concat(chunks);
    const safeName = (video.filename || "video").replace(/[^a-zA-Z0-9._-]/g, "_");
    const pdfFilename = `VideoGuard_Report_${id}_${safeName}.pdf`;

    res.setHeader("Content-Type", "application/pdf");
    res.setHeader("Content-Disposition", `attachment; filename="${pdfFilename}"`);
    res.setHeader("Content-Length", pdfBuffer.length);
    res.send(pdfBuffer);
  } catch (err) {
    console.error(`Unexpected error generating PDF report for video ${id}:`, err?.stack || err);
    if (!res.headersSent) {
      res.status(500).json({
        error: "Failed to generate PDF report",
        reason: err?.message || "Internal server error",
      });
    }
  }
});

// ---------- GET: proxy extracted frame JPG from Flask ----------
app.get("/api/videos/:id/frames/:job/:file", async (req, res) => {
  const { job, file } = req.params;
  try {
    const flaskUrl = `${FLASK_URL}/frames/${encodeURIComponent(job)}/${encodeURIComponent(file)}`;
    const streamResp = await axios.get(flaskUrl, { responseType: "stream" });
    res.setHeader("Content-Type", streamResp.headers["content-type"] || "image/jpeg");
    streamResp.data.pipe(res);
  } catch (err) {
    if (err.response?.status === 404) {
      return res.status(404).json({ error: `Frame '${file}' for job '${job}' not found` });
    }
    console.error("Frame proxy error:", err.message);
    res.status(502).json({ error: "Failed to proxy frame from AI Service" });
  }
});

// ---------- GET: fetch all videos with their analysis results (history list) ----------
app.get("/api/videos", async (req, res) => {
  try {
    const [rows] = await pool.query(`
      SELECT 
        v.video_id, v.filename, v.file_size, v.duration, v.format,
        v.upload_date, v.status, v.progress, v.fps, v.total_frames, v.error_message,
        r.result_id, r.edits_detected, r.confidence_score, r.analysis_date
      FROM videos v
      LEFT JOIN analysis_results r ON v.video_id = r.video_id
      ORDER BY v.upload_date DESC
    `);
    res.json(rows);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to fetch videos" });
  }
});

// ---------- GET: fetch single video (existing shape for analysis.tsx / audit) ----------
app.get("/api/videos/:id", async (req, res) => {
  try {
    const { id } = req.params;

    const [[video]] = await pool.query("SELECT * FROM videos WHERE video_id = ?", [id]);
    if (!video) return res.status(404).json({ error: "Video not found" });

    const [[result]] = await pool.query(
      "SELECT * FROM analysis_results WHERE video_id = ?",
      [id]
    );

    const [segments] = await pool.query(
      "SELECT * FROM edit_segments WHERE video_id = ? ORDER BY start_frame ASC",
      [id]
    );

    let frames = [];
    if (result) {
      const [frameRows] = await pool.query(
        "SELECT * FROM detected_frames WHERE result_id = ? ORDER BY frame_number ASC",
        [result.result_id]
      );
      frames = frameRows;
    }

    res.json({ video, result, segments, frames });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to fetch video details" });
  }
});

// ---------- DELETE: remove a video (also removes file and edit_segments) ----------
app.delete("/api/videos/:id", async (req, res) => {
  try {
    const { id } = req.params;
    const [[video]] = await pool.query("SELECT file_path FROM videos WHERE video_id = ?", [id]);
    if (!video) {
      return res.status(404).json({ error: "Video not found" });
    }

    if (video.file_path && fs.existsSync(video.file_path)) {
      try {
        fs.unlinkSync(video.file_path);
        console.log(`Deleted file from disk: ${video.file_path}`);
      } catch (fErr) {
        console.warn(`Could not delete file ${video.file_path}:`, fErr.message);
      }
    }

    await pool.query("DELETE FROM edit_segments WHERE video_id = ?", [id]);
    await pool.query("DELETE FROM videos WHERE video_id = ?", [id]);
    res.json({ message: "Video and associated results deleted successfully" });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to delete video" });
  }
});

// ---------- GET: stats summary (for history page cards) ----------
app.get("/api/stats", async (req, res) => {
  try {
    const [[stats]] = await pool.query(`
      SELECT 
        COUNT(*) AS total,
        SUM(CASE WHEN r.edits_detected > 5 THEN 1 ELSE 0 END) AS suspicious,
        SUM(CASE WHEN r.edits_detected <= 5 OR r.edits_detected IS NULL THEN 1 ELSE 0 END) AS clean
      FROM videos v
      LEFT JOIN analysis_results r ON v.video_id = r.video_id
    `);
    res.json(stats);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to fetch stats" });
  }
});

// ---------- POST: legacy mock endpoint (kept for backward compatibility) ----------
app.post("/api/videos", async (req, res) => {
  const conn = await pool.getConnection();
  try {
    const {
      filename,
      file_size,
      duration,
      format,
      total_frames,
      edits_detected,
      confidence_score,
      frames,
      user_id = 1,
    } = req.body;

    if (!filename) {
      return res.status(400).json({ error: "filename is required" });
    }

    await conn.beginTransaction();

    const [videoResult] = await conn.query(
      `INSERT INTO videos (user_id, filename, file_size, duration, format, status)
       VALUES (?, ?, ?, ?, ?, 'completed')`,
      [user_id, filename, file_size || 0, duration || 0, format || "MP4"]
    );
    const video_id = videoResult.insertId;

    const [analysisResult] = await conn.query(
      `INSERT INTO analysis_results (video_id, total_frames, edits_detected, confidence_score)
       VALUES (?, ?, ?, ?)`,
      [video_id, total_frames || 0, edits_detected || 0, confidence_score || 0]
    );
    const result_id = analysisResult.insertId;

    if (Array.isArray(frames) && frames.length > 0) {
      const values = frames.map((f) => [
        result_id,
        f.frame_number,
        f.timestamp,
        f.difference_score,
        f.is_suspicious || false,
      ]);
      await conn.query(
        `INSERT INTO detected_frames (result_id, frame_number, timestamp, difference_score, is_suspicious)
         VALUES ?`,
        [values]
      );
    }

    await conn.commit();
    res.status(201).json({ video_id, result_id, message: "Video saved successfully" });
  } catch (err) {
    await conn.rollback();
    console.error(err);
    res.status(500).json({ error: "Failed to save video" });
  } finally {
    conn.release();
  }
});

// ---------- Catch-all for unknown routes under /api ----------
app.all(["/api", "/api/*"], (req, res) => {
  res.status(404).json({
    error: "Unknown route",
    path: req.originalUrl || req.path,
  });
});

app.listen(PORT, () => {
  console.log(`✅ API server running at http://localhost:${PORT}`);
});
