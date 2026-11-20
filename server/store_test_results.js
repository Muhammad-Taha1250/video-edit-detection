import fs from "fs";
import path from "path";
import mysql from "mysql2/promise";

const pool = mysql.createPool({
  host: process.env.DB_HOST || "localhost",
  user: process.env.DB_USER || "root",
  password: process.env.DB_PASSWORD || "",
  database: process.env.DB_NAME || "video_edit_detection",
  waitForConnections: true,
  connectionLimit: 5,
});

async function storeVideoResult(resultFile, filename) {
  const result = JSON.parse(fs.readFileSync(resultFile, "utf8"));
  const conn = await pool.getConnection();
  try {
    await conn.beginTransaction();

    const fps = result.fps || 30.0;
    const totalFrames = result.total_frames || 0;
    const duration = result.duration || 0;
    const events = Array.isArray(result.events) ? result.events : [];
    const cutProbs = Array.isArray(result.cut_probabilities) ? result.cut_probabilities : [];
    const requestedBy = result.requested_by || "Not recorded";
    const caseRef = result.case_ref || null;
    const sha256 = result.sha256 || null;
    const filePath = result.dst_file || path.resolve("uploads", filename);
    const fileSize = result.file_size || 0;

    // Check if video already exists
    const [existingVideos] = await conn.query(
      "SELECT video_id FROM videos WHERE filename = ? ORDER BY video_id DESC LIMIT 1",
      [filename]
    );

    let videoId;
    if (existingVideos.length > 0) {
      videoId = existingVideos[0].video_id;
      await conn.query(
        `UPDATE videos 
         SET status = 'completed', progress = 100, fps = ?, total_frames = ?, duration = ?, 
             cut_probabilities = ?, file_path = ?, file_size = ?, requested_by = ?, case_ref = ?, 
             file_sha256 = ?, error_message = NULL
         WHERE video_id = ?`,
        [fps, totalFrames, duration, JSON.stringify(cutProbs), filePath, fileSize, requestedBy, caseRef, sha256, videoId]
      );
    } else {
      const [insVideo] = await conn.query(
        `INSERT INTO videos (filename, file_size, format, file_path, status, progress, duration, fps, total_frames, cut_probabilities, requested_by, case_ref, file_sha256)
         VALUES (?, ?, ?, ?, 'completed', 100, ?, ?, ?, ?, ?, ?, ?)`,
        [
          filename,
          fileSize,
          path.extname(filename).replace(".", "").toUpperCase(),
          filePath,
          duration,
          fps,
          totalFrames,
          JSON.stringify(cutProbs),
          requestedBy,
          caseRef,
          sha256,
        ]
      );
      videoId = insVideo.insertId;
    }

    let avgConfidence = 95.0;
    if (events.length > 0) {
      const sum = events.reduce((acc, ev) => acc + (ev.confidence || 0), 0);
      avgConfidence = Math.round((sum / events.length) * 1000) / 10;
    }

    const cadenceJson = result.cadence ? JSON.stringify(result.cadence) : null;
    const [existingRes] = await conn.query(
      "SELECT result_id FROM analysis_results WHERE video_id = ?",
      [videoId]
    );

    let resultId;
    if (existingRes.length > 0) {
      resultId = existingRes[0].result_id;
      await conn.query(
        `UPDATE analysis_results 
         SET total_frames = ?, edits_detected = ?, confidence_score = ?, model_name = 'VideoEditDetect v3', 
             model_version = '3.0.0', cut_probabilities = ?, cadence = ?, analysis_date = NOW()
         WHERE result_id = ?`,
        [totalFrames, events.length, avgConfidence, JSON.stringify(cutProbs), cadenceJson, resultId]
      );
    } else {
      const [insRes] = await conn.query(
        `INSERT INTO analysis_results (video_id, total_frames, edits_detected, confidence_score, model_name, model_version, cut_probabilities, cadence)
         VALUES (?, ?, ?, ?, 'VideoEditDetect v3', '3.0.0', ?, ?)`,
        [videoId, totalFrames, events.length, avgConfidence, JSON.stringify(cutProbs), cadenceJson]
      );
      resultId = insRes.insertId;
    }

    await conn.query("DELETE FROM edit_segments WHERE video_id = ?", [videoId]);
    await conn.query("DELETE FROM detected_frames WHERE result_id = ?", [resultId]);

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
    }

    await conn.commit();
    console.log(`Stored ${filename} as video_id: ${videoId}`);
    return videoId;
  } catch (err) {
    await conn.rollback();
    throw err;
  } finally {
    conn.release();
  }
}

async function main() {
  const v1 = await storeVideoResult("result_src_12.MP4.json", "src_12.MP4");
  const v2 = await storeVideoResult("result_clip1_deletion.mp4.json", "clip1_deletion.mp4");
  console.log(`Done! src_12 video_id = ${v1}, clip1_deletion video_id = ${v2}`);
  await pool.end();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
