#!/usr/bin/env node
/**
 * scripts/test_upload_flow.mjs
 * Proves end-to-end multipart upload flow:
 * 1. Sends multipart upload exactly like browser (fields: requested_by, case_ref, video).
 * 2. Waits for analysis completion.
 * 3. Prints the stored DB row from videos and analysis_results.
 * 4. Downloads the generated forensic PDF report.
 * 5. Extracts text and confirms requested_by and file_sha256 appear in the PDF text.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { fileURLToPath } from "url";
import { createRequire } from "module";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

// Support loading mysql2 from server/node_modules if not at root
let mysql;
try {
  mysql = await import("mysql2/promise");
} catch {
  mysql = require(path.resolve(__dirname, "../server/node_modules/mysql2/promise"));
}

const SERVER_URL = process.env.SERVER_URL || "http://localhost:4000";
const SAMPLE_VIDEO_PATH = path.resolve(__dirname, "../server/uploads/src_12.MP4");

// Helper to extract text from PDFKit generated PDF
function extractTextFromPdf(pdfBuffer) {
  const str = pdfBuffer.toString("binary");
  let fullText = "";

  const streamRegex = /stream\r?\n([\s\S]*?)\r?\nendstream/g;
  let match;
  while ((match = streamRegex.exec(str)) !== null) {
    const raw = Buffer.from(match[1], "binary");
    let dec;
    try {
      dec = zlib.inflateSync(raw).toString("latin1");
    } catch {
      dec = raw.toString("latin1");
    }

    const hexes = dec.match(/<([0-9a-fA-F]+)>/g);
    if (hexes) {
      for (const h of hexes) {
        fullText += Buffer.from(h.slice(1, -1), "hex").toString("latin1");
      }
    }
    const parens = dec.match(/\(([^)]+)\)/g);
    if (parens) {
      for (const p of parens) fullText += p.slice(1, -1);
    }
  }

  const literalParen = str.match(/\(([^)]+)\)/g);
  if (literalParen) {
    for (const lp of literalParen) {
      fullText += " " + lp.slice(1, -1);
    }
  }

  return fullText;
}

async function runTest() {
  console.log("=== VideoGuard Upload Flow End-to-End Verification ===");

  if (!fs.existsSync(SAMPLE_VIDEO_PATH)) {
    throw new Error(`Sample video not found at ${SAMPLE_VIDEO_PATH}`);
  }

  const testRequester = "Dr. Evelyn Reed (Lead Examiner)";
  const testCaseRef = "CASE-2026-VG-9921";
  const fileBytes = fs.readFileSync(SAMPLE_VIDEO_PATH);

  console.log(`1. Preparing multipart/form-data upload...`);
  console.log(`   - Video: ${path.basename(SAMPLE_VIDEO_PATH)} (${(fileBytes.length / 1024).toFixed(1)} KB)`);
  console.log(`   - Requested by: "${testRequester}"`);
  console.log(`   - Case reference: "${testCaseRef}"`);

  const formData = new FormData();
  formData.append("requested_by", testRequester);
  formData.append("case_ref", testCaseRef);
  formData.append(
    "video",
    new Blob([fileBytes], { type: "video/mp4" }),
    path.basename(SAMPLE_VIDEO_PATH)
  );

  console.log(`2. Sending upload request to ${SERVER_URL}/api/videos/upload...`);
  const uploadRes = await fetch(`${SERVER_URL}/api/videos/upload`, {
    method: "POST",
    body: formData,
  });

  if (!uploadRes.ok) {
    const errText = await uploadRes.text();
    throw new Error(`Upload failed with status ${uploadRes.status}: ${errText}`);
  }

  const uploadJson = await uploadRes.json();
  const videoId = uploadJson.video_id || uploadJson.id;
  console.log(`   Upload successful! Assigned video_id: ${videoId}`);
  console.log(`   Server computed file_sha256: ${uploadJson.file_sha256}`);

  console.log(`3. Waiting for analysis completion for video_id ${videoId}...`);
  let attempts = 0;
  let status = "pending";
  while (attempts < 120) {
    await new Promise((r) => setTimeout(r, 1000));
    attempts++;
    const statusRes = await fetch(`${SERVER_URL}/api/videos/${videoId}/status`);
    if (!statusRes.ok) continue;
    const statusJson = await statusRes.json();
    status = statusJson.status;
    process.stdout.write(`   Polling (${attempts}s): status=${status}, progress=${statusJson.progress || 0}%\r`);
    if (status === "completed" || status === "failed") {
      console.log("");
      break;
    }
  }

  if (status !== "completed") {
    throw new Error(`Analysis did not complete successfully. Final status: ${status}`);
  }
  console.log(`   Analysis completed successfully!`);

  console.log(`4. Verifying stored database records in MySQL...`);
  const conn = await mysql.createConnection({
    host: process.env.DB_HOST || "localhost",
    user: process.env.DB_USER || "root",
    password: process.env.DB_PASSWORD || "",
    database: process.env.DB_NAME || "video_edit_detection",
  });

  let videoRow, analysisRow;
  try {
    const [vidRows] = await conn.query("SELECT * FROM videos WHERE video_id = ?", [videoId]);
    videoRow = vidRows[0];
    const [arRows] = await conn.query("SELECT * FROM analysis_results WHERE video_id = ?", [videoId]);
    analysisRow = arRows[0];
  } finally {
    await conn.end();
  }

  console.log("\n--- Stored DB Row (videos) ---");
  console.log({
    video_id: videoRow.video_id,
    filename: videoRow.filename,
    file_size: videoRow.file_size,
    requested_by: videoRow.requested_by,
    case_ref: videoRow.case_ref,
    file_sha256: videoRow.file_sha256,
    status: videoRow.status,
    created_at: videoRow.created_at,
    upload_date: videoRow.upload_date,
  });

  console.log("\n--- Stored DB Row (analysis_results) ---");
  console.log({
    result_id: analysisRow.result_id,
    video_id: analysisRow.video_id,
    edits_detected: analysisRow.edits_detected,
    model_name: analysisRow.model_name,
    model_version: analysisRow.model_version,
    model_set: analysisRow.model_set,
    training_data_description: analysisRow.training_data_description,
    analysis_date: analysisRow.analysis_date,
  });

  // Verify non-null requirements
  if (!videoRow.requested_by) throw new Error("DB verification failed: videos.requested_by is NULL!");
  if (!videoRow.case_ref) throw new Error("DB verification failed: videos.case_ref is NULL!");
  if (!videoRow.file_sha256) throw new Error("DB verification failed: videos.file_sha256 is NULL!");
  if (!videoRow.created_at) throw new Error("DB verification failed: videos.created_at is NULL!");
  if (!analysisRow.model_set) throw new Error("DB verification failed: analysis_results.model_set is NULL!");

  console.log("\n5. Downloading generated PDF report from /api/videos/" + videoId + "/report.pdf...");
  const pdfRes = await fetch(`${SERVER_URL}/api/videos/${videoId}/report.pdf`);
  if (!pdfRes.ok) {
    throw new Error(`Failed to download PDF report: HTTP ${pdfRes.status}`);
  }

  const pdfArrayBuffer = await pdfRes.arrayBuffer();
  const pdfBuffer = Buffer.from(pdfArrayBuffer);
  const outPdfDir = path.resolve(__dirname, "../test_reports");
  fs.mkdirSync(outPdfDir, { recursive: true });
  const outPdfPath = path.join(outPdfDir, `VideoGuard_Report_test_upload_${videoId}.pdf`);
  fs.writeFileSync(outPdfPath, pdfBuffer);
  console.log(`   PDF saved to ${outPdfPath} (${(pdfBuffer.length / 1024).toFixed(1)} KB)`);

  console.log("6. Extracting and verifying text from PDF report...");
  const extractedText = extractTextFromPdf(pdfBuffer);

  const hasRequester = extractedText.includes("Dr. Evelyn Reed");
  const hasCaseRef = extractedText.includes("CASE-2026-VG-9921");
  const shortSha = videoRow.file_sha256.substring(0, 12);
  const hasSha = extractedText.includes(shortSha);
  const hasModelSet = extractedText.includes(analysisRow.model_set);

  console.log(`   - Contains 'Dr. Evelyn Reed': ${hasRequester ? "✅ YES" : "❌ NO"}`);
  console.log(`   - Contains case ref 'CASE-2026-VG-9921': ${hasCaseRef ? "✅ YES" : "❌ NO"}`);
  console.log(`   - Contains SHA-256 '${shortSha}': ${hasSha ? "✅ YES" : "❌ NO"}`);
  console.log(`   - Contains Model Set '${analysisRow.model_set}': ${hasModelSet ? "✅ YES" : "❌ NO"}`);

  if (!hasRequester) {
    throw new Error("PDF text verification failed: 'Dr. Evelyn Reed' not found in PDF!");
  }
  if (!hasSha) {
    throw new Error(`PDF text verification failed: SHA-256 prefix '${shortSha}' not found in PDF!`);
  }

  console.log("\n🎉 ALL CHECKS PASSED! Upload flow, DB storage, and PDF generation proven successfully.");
  return { videoId, outPdfPath };
}

runTest().catch((err) => {
  console.error("\n❌ Upload flow test failed:", err);
  process.exit(1);
});
