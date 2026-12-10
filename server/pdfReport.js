// ==========================================================
// VideoGuard - Forensic Video Edit Analysis Report Generator
// Generates publication-grade, human-readable forensic reports.
// ==========================================================

import PDFDocument from "pdfkit";
import path from "path";
import fs from "fs";

/**
 * Brand color palette matching the VideoGuard UI
 */
const COLORS = {
  primary: "#0f172a",       // slate-900
  secondary: "#334155",     // slate-700
  muted: "#64748b",         // slate-500
  border: "#e2e8f0",        // slate-200
  borderDark: "#cbd5e1",    // slate-300
  cardBg: "#f8fafc",        // slate-50
  cardBgAlt: "#f1f5f9",     // slate-100
  brandIndigo: "#4338ca",   // indigo-700
  brandIndigoDark: "#1e1b4b", // indigo-950
  brandViolet: "#6366f1",   // indigo-500
  brandPurple: "#8b5cf6",   // violet-500

  // Alert colors
  redText: "#991b1b",
  redBg: "#fef2f2",
  redBorder: "#dc2626",

  amberText: "#92400e",
  amberBg: "#fffbeb",
  amberBorder: "#d97706",

  greenText: "#166534",
  greenBg: "#f0fdf4",
  greenBorder: "#16a34a",
};

/**
 * Maps edit type to friendly human-readable label
 */
export function getFriendlyEditName(type) {
  const norm = (type || "").toLowerCase().trim();
  switch (norm) {
    case "insertion":
      return "Inserted segment";
    case "duplication":
      return "Repeated segment";
    case "scene_cut":
      return "Scene change or cut";
    case "deletion":
      return "Same-shot cut (possible deletion)";
    case "frame_drop":
      return "Dropped frames";
    case "possible_edit":
      return "Possible edit (type uncertain)";
    default:
      return type ? type.replace(/_/g, " ") : "Unclassified edit";
  }
}

/**
 * Returns hedged, non-definitive explanatory text
 * (Strict forensic rule: no "manipulated" or "indicating footage was removed")
 */
function getHedgedExplanation(type) {
  const norm = (type || "").toLowerCase().trim();
  switch (norm) {
    case "insertion":
      return "This pattern is consistent with an inserted segment spliced into the footage before the prior shot resumes.";
    case "duplication":
      return "This pattern is consistent with repeated or held frames, suggesting cloned or looped content.";
    case "scene_cut":
      return "This pattern is consistent with an abrupt transition between two distinct scenes or camera angles.";
    case "deletion":
      return "This pattern is consistent with a sudden visual discontinuity within the same shot, suggesting potential excision of frames.";
    case "frame_drop":
      return "This pattern is consistent with skipped frames causing a temporal irregularity.";
    case "possible_edit":
      return "A temporal irregularity was localized here, but the edit type could not be determined reliably.";
    default:
      return "This pattern is consistent with an anomalous temporal transition at this point in the timeline.";
  }
}

/**
 * Reliability rule of the v5_twostage model (mirrors ai-service/pipeline/two_stage_v5.py):
 * low whenever confidence < 0.50, otherwise the class-based out-of-fold precision map.
 */
const RELIABILITY_MAP = {
  scene_cut: "high",
  insertion: "high",
  duplication: "medium",
  deletion: "low",
  frame_drop: "low",
  possible_edit: "low",
};

export function normalizeConfidence(ev) {
  let c = ev && ev.confidence != null ? Number(ev.confidence) : 0;
  if (!isFinite(c)) c = 0;
  return c > 1 ? c / 100 : c;
}

export function computeReliability(ev) {
  if (ev && typeof ev.reliability === "string" && ev.reliability) return ev.reliability.toLowerCase();
  if (normalizeConfidence(ev) < 0.5) return "low";
  return RELIABILITY_MAP[String((ev && (ev.edit_type || ev.type)) || "").toLowerCase().trim()] || "low";
}

/**
 * Reliability-based styling (replaces the legacy z-score based High/Medium/Low confidence).
 * Confidence % is the Stage 2 class probability; reliability is the class precision tier.
 */
export function classifyConfidence(ev) {
  const rel = computeReliability(ev);
  const level = rel.charAt(0).toUpperCase() + rel.slice(1);
  const pct = Math.round(normalizeConfidence(ev) * 100);
  const label = `${pct}% | Reliability: ${level}`;
  if (rel === "high") {
    return { level, label, color: COLORS.redBorder, text: COLORS.redText, bg: COLORS.redBg };
  }
  return { level, label, color: COLORS.amberBorder, text: COLORS.amberText, bg: COLORS.amberBg };
}

export const NO_EDITS_TEXT =
  "No edits detected at the current sensitivity. This check cannot rule out subtle edits.";

/**
 * Formats time in seconds as mm:ss.s
 */
function formatTime(seconds) {
  if (seconds == null || isNaN(seconds)) return "00:00.0";
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  const mStr = String(m).padStart(2, "0");
  const sStr = s.toFixed(1).padStart(4, "0");
  return `${mStr}:${sStr}`;
}

/**
 * Formats file size in MB or KB
 */
function formatFileSize(bytes) {
  if (!bytes || isNaN(bytes)) return "Not recorded";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(2)} MB`;
  const kb = bytes / 1024;
  return `${kb.toFixed(1)} KB`;
}

/**
 * Formats date in UTC and Pakistan Time (PKT, UTC+5)
 * Format: YYYY-MM-DD HH:mm:ss UTC (YYYY-MM-DD HH:mm:ss PKT)
 */
function formatUtcAndPkt(dateInput) {
  if (!dateInput) return "Not recorded";
  const d = new Date(dateInput);
  if (isNaN(d.getTime())) return "Not recorded";

  const pad = (n) => String(n).padStart(2, "0");
  const uYear = d.getUTCFullYear();
  const uMonth = pad(d.getUTCMonth() + 1);
  const uDay = pad(d.getUTCDate());
  const uHours = pad(d.getUTCHours());
  const uMin = pad(d.getUTCMinutes());
  const uSec = pad(d.getUTCSeconds());
  const utcStr = `${uYear}-${uMonth}-${uDay} ${uHours}:${uMin}:${uSec} UTC`;

  const pktDate = new Date(d.getTime() + 5 * 60 * 60 * 1000);
  const pYear = pktDate.getUTCFullYear();
  const pMonth = pad(pktDate.getUTCMonth() + 1);
  const pDay = pad(pktDate.getUTCDate());
  const pHours = pad(pktDate.getUTCHours());
  const pMin = pad(pktDate.getUTCMinutes());
  const pSec = pad(pktDate.getUTCSeconds());
  const pktStr = `${pYear}-${pMonth}-${pDay} ${pHours}:${pMin}:${pSec} PKT`;

  return `${utcStr} (${pktStr})`;
}

/**
 * Formats SHA-256 hash wrapped across 2 lines of 32 characters in monospace
 */
function formatSha256(hash) {
  if (!hash || typeof hash !== "string" || hash.trim().length < 32) {
    return "Not recorded";
  }
  const clean = hash.trim();
  if (clean.length === 64) {
    return `${clean.substring(0, 32)}\n${clean.substring(32)}`;
  }
  return clean;
}

/**
 * Locates an extracted evidence frame on disk
 */
function findFramePath(fInfo) {
  if (!fInfo) return null;
  const candidates = [];
  if (fInfo.relative_path) {
    candidates.push(path.resolve("../ai-service", fInfo.relative_path));
    candidates.push(path.resolve("ai-service", fInfo.relative_path));
    candidates.push(path.resolve(fInfo.relative_path));
  }
  if (fInfo.filename && fInfo.url) {
    const parts = fInfo.url.split("/").filter(Boolean);
    if (parts.length >= 2) {
      const jobId = parts[parts.length - 2];
      const fn = parts[parts.length - 1];
      candidates.push(path.resolve("../ai-service/extracted_frames", jobId, fn));
      candidates.push(path.resolve("ai-service/extracted_frames", jobId, fn));
      candidates.push(path.resolve("server/uploads", fn));
    }
  }
  if (fInfo.filename) {
    candidates.push(path.resolve("ai-service/extracted_frames", fInfo.filename));
  }
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return null;
}

/**
 * Generates the full VideoGuard forensic analysis PDF report
 *
 * @param {Object} data - Analysis data matching /results
 * @param {NodeJS.WritableStream} outStream - Stream to write PDF to
 * @returns {Promise<void>}
 */
export async function generatePdfReport(data, outStream) {
  return new Promise((resolve, reject) => {
    const doc = new PDFDocument({
      size: "A4",
      margins: { top: 35, bottom: 35, left: 40, right: 40 },
      bufferPages: true,
      info: {
        Title: `VideoGuard Report - ${data.summary?.filename || "Video Analysis"}`,
        Author: "VideoGuard Forensic Analysis System",
        Subject: "Video Edit Detection and Temporal Authenticity Verification",
      },
    });

    doc.on("error", reject);
    outStream.on("error", reject);
    outStream.on("finish", resolve);

    doc.pipe(outStream);

    const summary = data.summary || {};
    const events = (data.events || []).slice().sort((a, b) => (a.start_frame || 0) - (b.start_frame || 0));
    const cadence = data.cadence || summary.cadence || null;

    const videoId = summary.video_id || data.video_id || 0;
    const genDate = new Date();
    const reportYear = genDate.getUTCFullYear();
    const reportId = `VG-${reportYear}-${String(videoId).padStart(6, "0")}`;

    const pageWidth = 595.28;
    const pageHeight = 841.89;
    const margin = 40;
    const contentWidth = pageWidth - 2 * margin; // 515.28 pt
    const maxContentY = 790; // Bottom limit before footer

    // Widow control helper
    const ensureSpace = (neededHeight) => {
      if (doc.y + neededHeight > maxContentY) {
        doc.addPage();
        doc.y = 48; // Start below running header
      }
    };

    // Determine Overall Verdict
    let highCount = 0;
    for (const ev of events) {
      const conf = classifyConfidence(ev);
      if (conf.level === "High") highCount++;
    }

    const cadencePeriodic = Boolean(cadence && (cadence.periodic === true || cadence.detected === true));

    let verdictStatus = "clean"; // "edits_detected" | "possible_edits" | "clean"
    if (highCount > 0 || cadencePeriodic) {
      verdictStatus = "edits_detected";
    } else if (events.length > 0) {
      verdictStatus = "possible_edits";
    }

    const isCleanReport = events.length === 0;
    const thresholdModeStr = summary.threshold_mode || data.threshold_mode || "Not recorded";
    const candidateList = Array.isArray(data.candidates) ? data.candidates : null;

    // Helper: section headings
    const sectionHeading = (title) => {
      doc
        .fillColor(COLORS.primary)
        .font("Helvetica-Bold")
        .fontSize(9.5)
        .text(title, margin, doc.y);
      doc.y += 3;
    };

    // =========================================================
    // PAGE 1: TITLE BLOCK & EXECUTIVE SUMMARY
    // =========================================================
    doc.y = 46;

    // Document Header Title Block
    doc
      .fillColor(COLORS.primary)
      .font("Helvetica-Bold")
      .fontSize(15)
      .text(`Forensic Edit Analysis: ${summary.filename || "Video File"}`, margin, doc.y, { width: contentWidth });

    doc
      .fillColor(COLORS.muted)
      .font("Helvetica")
      .fontSize(8)
      .text("Automated temporal discontinuity, cut, splice, and cadence authenticity verification", margin, doc.y + 2);

    doc.y += 10;

    // Executive Summary Box Container
    const execBoxY = doc.y;
    let bannerTitle = "";
    let bannerSub = "";
    let bannerCadenceLine = null;
    let bannerBg = COLORS.greenBg;
    let bannerBorder = COLORS.greenBorder;
    let bannerTextColor = COLORS.greenText;

    if (verdictStatus === "edits_detected") {
      bannerBg = COLORS.redBg;
      bannerBorder = COLORS.redBorder;
      bannerTextColor = COLORS.redText;
      bannerTitle = "EDITS DETECTED";
      bannerSub = "One or more segments show strong signs of editing and should be reviewed by a person.";
      if (cadencePeriodic) {
        const periodP = cadence.period || cadence.period_frames || cadence.pattern_period || "P";
        const confPct = Math.round((cadence.confidence || cadence.acf_peak || 0.85) * 100);
        bannerCadenceLine = `Cadence analysis: repeating removal pattern detected (period ~${periodP} frames, confidence ${confPct}%).`;
      }
    } else if (verdictStatus === "possible_edits") {
      bannerBg = COLORS.amberBg;
      bannerBorder = COLORS.amberBorder;
      bannerTextColor = COLORS.amberText;
      bannerTitle = "POSSIBLE EDITS - MANUAL REVIEW NEEDED";
      bannerSub = "Potential anomalies detected; manual examination recommended to confirm or rule out edits.";
    } else {
      bannerBg = COLORS.greenBg;
      bannerBorder = COLORS.greenBorder;
      bannerTextColor = COLORS.greenText;
      bannerTitle = "NO EDITS DETECTED";
      bannerSub = NO_EDITS_TEXT;
    }

    const bannerH = bannerCadenceLine ? 50 : 40;
    doc
      .roundedRect(margin, execBoxY, contentWidth, bannerH, 4)
      .fillAndStroke(bannerBg, bannerBorder);

    // Banner Vector Icon
    if (verdictStatus === "clean") {
      const chkX = margin + 14;
      const chkY = execBoxY + 12;
      doc
        .save()
        .circle(chkX + 7, chkY + 7, 7)
        .fill(COLORS.greenBorder)
        .lineWidth(1.5)
        .strokeColor("#ffffff")
        .moveTo(chkX + 3.5, chkY + 7)
        .lineTo(chkX + 6, chkY + 9.5)
        .lineTo(chkX + 11, chkY + 4.5)
        .stroke()
        .restore();
    } else {
      const triX = margin + 14;
      const triY = execBoxY + 10;
      doc
        .save()
        .polygon([triX, triY + 13], [triX + 7.5, triY], [triX + 15, triY + 13])
        .fill(bannerBorder)
        .rect(triX + 6.6, triY + 4, 1.8, 4.5)
        .fill("#ffffff")
        .circle(triX + 7.5, triY + 10.5, 0.9)
        .fill("#ffffff")
        .restore();
    }

    doc
      .fillColor(bannerTextColor)
      .font("Helvetica-Bold")
      .fontSize(11.5)
      .text(bannerTitle, margin + 36, execBoxY + 7.5);

    doc
      .fillColor(COLORS.secondary)
      .font("Helvetica")
      .fontSize(8)
      .text(bannerSub, margin + 36, execBoxY + 22.5);

    if (bannerCadenceLine) {
      doc
        .fillColor(COLORS.redText)
        .font("Helvetica-Bold")
        .fontSize(7.5)
        .text(bannerCadenceLine, margin + 36, execBoxY + 35);
    }

    doc.y = execBoxY + bannerH + 6;

    // 4-Cell Key Facts Row (in executive summary)
    const factsY = doc.y;
    const factsH = 34;
    const cellW = (contentWidth - 18) / 4;

    const keyFacts = [
      { label: "PREPARED FOR", val: summary.requested_by || "Not recorded", boldVal: true },
      { label: "ORG / CASE REF", val: summary.case_ref || "Not recorded", boldVal: false },
      { label: "EVENTS DETECTED", val: `${events.length} (${highCount} high reliability)`, boldVal: true },
      { label: "THRESHOLD MODE", val: thresholdModeStr, boldVal: true },
    ];

    keyFacts.forEach((kf, idx) => {
      const cX = margin + idx * (cellW + 6);
      doc
        .roundedRect(cX, factsY, cellW, factsH, 3)
        .fillAndStroke(COLORS.cardBg, COLORS.border);

      doc
        .font("Helvetica-Bold")
        .fontSize(6)
        .fillColor(COLORS.muted)
        .text(kf.label, cX + 6, factsY + 5, { width: cellW - 12 });

      doc
        .font(kf.boldVal ? "Helvetica-Bold" : "Helvetica")
        .fontSize(7.5)
        .fillColor(COLORS.primary)
        .text(kf.val, cX + 6, factsY + 16, { width: cellW - 12, lineBreak: false, ellipsis: true });
    });

    doc.y = factsY + factsH + 5;

    // Sign-off Reference Line: "Requested by: <name>"
    doc
      .font("Helvetica-Bold")
      .fontSize(7.5)
      .fillColor(COLORS.secondary)
      .text(`Requested by: ${summary.requested_by || "Not recorded"}`, margin + 2, doc.y);

    doc.y += 11;

    // =========================================================
    // INTEGRITY & CHAIN OF CUSTODY TABLE
    // =========================================================
    sectionHeading("Integrity & Chain of Custody");

    const integrityY = doc.y;
    const rowH = 15.5;
    const doubleRowH = 25; // For SHA-256 (wrapped over 2 lines)

    // Calculate analysis duration
    let analysisDurationStr = "Not recorded";
    const uploadTimeVal = summary.created_at || summary.upload_date;
    if (uploadTimeVal && summary.analysis_date) {
      const t1 = new Date(uploadTimeVal).getTime();
      const t2 = new Date(summary.analysis_date).getTime();
      if (!isNaN(t1) && !isNaN(t2) && t2 >= t1) {
        const diffSec = (t2 - t1) / 1000;
        analysisDurationStr = `${diffSec.toFixed(1)} s`;
      }
    }

    const modelSetDisplay = summary.model_set || "Not recorded";
    const trainingDescDisplay = summary.training_data_description || "Not recorded";
    const modelFullStr = `${modelSetDisplay} — ${trainingDescDisplay}`;

    const integrityFields = [
      { label: "File name", val: summary.filename || "Not recorded", mono: false, twoLines: false },
      { label: "File size", val: formatFileSize(summary.file_size), mono: false, twoLines: false },
      { label: "SHA-256", val: formatSha256(summary.file_sha256), mono: true, twoLines: true },
      { label: "Received (Upload time)", val: formatUtcAndPkt(uploadTimeVal), mono: false, twoLines: false },
      { label: "Analysis completed", val: formatUtcAndPkt(summary.analysis_date), mono: false, twoLines: false },
      { label: "Report generated", val: formatUtcAndPkt(genDate), mono: false, twoLines: false },
      { label: "Analysis duration", val: analysisDurationStr, mono: false, twoLines: false },
      { label: "Threshold mode", val: thresholdModeStr, mono: false, twoLines: false },
      { label: "System version", val: "VideoGuard v3.1.0 (Express + Flask AI Engine)", mono: false, twoLines: false },
      { label: "Model set & training", val: modelFullStr, mono: false, twoLines: false },
    ];

    const totalTableH = integrityFields.reduce((sum, f) => sum + (f.twoLines ? doubleRowH : rowH), 0);

    doc
      .roundedRect(margin, integrityY, contentWidth, totalTableH, 4)
      .fillAndStroke(COLORS.cardBg, COLORS.border);

    const labelColW = 135;
    let curRowY = integrityY;

    integrityFields.forEach((field, fIdx) => {
      const thisH = field.twoLines ? doubleRowH : rowH;

      if (fIdx > 0) {
        doc
          .moveTo(margin, curRowY)
          .lineTo(margin + contentWidth, curRowY)
          .strokeColor(COLORS.border)
          .lineWidth(0.5)
          .stroke();
      }

      doc
        .font("Helvetica-Bold")
        .fontSize(7)
        .fillColor(COLORS.secondary)
        .text(field.label, margin + 8, curRowY + (field.twoLines ? 4.5 : 3.8), { width: labelColW, lineBreak: false });

      if (field.mono && field.val !== "Not recorded") {
        doc
          .font("Courier")
          .fontSize(7)
          .fillColor(COLORS.primary)
          .text(field.val, margin + labelColW + 8, curRowY + 3, { width: contentWidth - labelColW - 16, lineBreak: true });
      } else {
        doc
          .font("Helvetica")
          .fontSize(7)
          .fillColor(COLORS.primary)
          .text(field.val, margin + labelColW + 8, curRowY + 3.8, { width: contentWidth - labelColW - 16, lineBreak: false, ellipsis: true });
      }

      curRowY += thisH;
    });

    doc.y = integrityY + totalTableH + 9;

    // =========================================================
    // "HOW THE ANALYSIS WORKS" (4 BULLETED LINES — FIXED NO OVERLAP)
    // =========================================================
    sectionHeading("How the Analysis Works");

    const howBoxY = doc.y;
    const methodology = [
      { step: "1. Frame-pair features:", desc: "Computes pixel-level difference metrics, color histogram correlations, and perceptual hashes across consecutive video frames." },
      { step: "2. Edit detection:", desc: "Identifies anomalies characteristic of splices, insertions, frame duplications, and scene cuts using trained forensic classifiers." },
      { step: "3. Periodic removal check:", desc: "Evaluates autocorrelation functions across the sequence to detect rhythmic, cyclical, or periodic frame excisions." },
      { step: "4. Evidence frames:", desc: "Extracts and archives exact frame pairs before and after candidate edit points for objective human inspection." },
    ];

    const stepLabelW = 115;
    const descTextW = contentWidth - stepLabelW - 22;

    // Calculate total box height dynamically to eliminate any overlap
    let calculatedHowH = 10;
    methodology.forEach((m) => {
      const h = doc.heightOfString(m.desc, { width: descTextW, fontSize: 6.8, font: "Helvetica" });
      calculatedHowH += Math.max(12, h + 3);
    });

    doc
      .roundedRect(margin, howBoxY, contentWidth, calculatedHowH, 4)
      .fillAndStroke(COLORS.cardBg, COLORS.border);

    let curItemY = howBoxY + 6;
    methodology.forEach((m) => {
      doc
        .font("Helvetica-Bold")
        .fontSize(6.8)
        .fillColor(COLORS.primary)
        .text(m.step, margin + 8, curItemY, { width: stepLabelW, lineBreak: false });

      doc
        .font("Helvetica")
        .fontSize(6.8)
        .fillColor(COLORS.secondary)
        .text(m.desc, margin + 8 + stepLabelW, curItemY, { width: descTextW, lineBreak: true });

      const itemH = doc.heightOfString(m.desc, { width: descTextW, fontSize: 6.8, font: "Helvetica" });
      curItemY += Math.max(12, itemH + 3);
    });

    doc.y = howBoxY + calculatedHowH + 9;

    // =========================================================
    // TIMELINE BAR (Ticks every 10% + Numbered Markers)
    // =========================================================
    sectionHeading("Video Timeline Overview");

    const totalDur = summary.duration || (events.length > 0 ? Math.max(...events.map((e) => e.end_time || 0)) : 10) || 10;
    const timelineY = doc.y;
    const timelineH = 10;

    // Timeline Bar Track
    doc
      .roundedRect(margin, timelineY, contentWidth, timelineH, 3)
      .fillAndStroke(COLORS.cardBgAlt, COLORS.borderDark);

    // Event segments / markers on track
    events.forEach((ev, eIdx) => {
      const conf = classifyConfidence(ev);
      const sT = Math.max(0, ev.start_time || 0);
      const eT = Math.max(sT, ev.end_time != null ? ev.end_time : sT);

      const xS = margin + (sT / totalDur) * contentWidth;
      const xE = margin + (eT / totalDur) * contentWidth;
      const segW = Math.max(5, xE - xS);

      const markerColor = conf.level === "High" ? COLORS.redBorder : COLORS.amberBorder;
      doc
        .roundedRect(Math.min(margin + contentWidth - segW, Math.max(margin, xS)), timelineY, segW, timelineH, 2)
        .fill(markerColor);

      // Marker badge circle with event index above bar
      const badgeCenterX = Math.min(margin + contentWidth - 5, Math.max(margin + 5, xS + segW / 2));
      doc
        .save()
        .circle(badgeCenterX, timelineY - 4, 4)
        .fill(markerColor)
        .fillColor("#ffffff")
        .font("Helvetica-Bold")
        .fontSize(5)
        .text(String(eIdx + 1), badgeCenterX - 4, timelineY - 6, { width: 8, align: "center" })
        .restore();
    });

    // 10% Ticks along timeline
    const ticksY = timelineY + timelineH;
    for (let t = 0; t <= 10; t++) {
      const frac = t / 10;
      const tickX = margin + frac * contentWidth;
      const tVal = frac * totalDur;

      doc
        .moveTo(tickX, ticksY)
        .lineTo(tickX, ticksY + 2.5)
        .strokeColor(COLORS.muted)
        .lineWidth(0.5)
        .stroke();

      const tLabel = `${(frac * 100).toFixed(0)}% (${formatTime(tVal)})`;
      const lblAlign = t === 0 ? "left" : t === 10 ? "right" : "center";
      const lblX = t === 0 ? tickX : t === 10 ? tickX - 50 : tickX - 25;

      doc
        .font("Helvetica")
        .fontSize(5.5)
        .fillColor(COLORS.muted)
        .text(tLabel, lblX, ticksY + 3.5, { width: 50, align: lblAlign });
    }

    // Legend below timeline
    const legendY = ticksY + 14;
    doc
      .circle(margin + 4, legendY + 3.5, 3)
      .fill(COLORS.redBorder);
    doc
      .font("Helvetica")
      .fontSize(6.5)
      .fillColor(COLORS.secondary)
      .text("High reliability", margin + 10, legendY + 1);

    doc
      .circle(margin + 115, legendY + 3.5, 3)
      .fill(COLORS.amberBorder);
    doc
      .font("Helvetica")
      .fontSize(6.5)
      .fillColor(COLORS.secondary)
      .text("Medium / Low reliability", margin + 121, legendY + 1);

    doc.y = legendY + 13;

    // Helper: Render Stage 1/2 candidate list (frames the model examined, with top class + probability)
    const renderCandidateList = () => {
      ensureSpace(60);
      sectionHeading("Candidate List (points examined by the detector)");
      if (!candidateList) {
        doc
          .font("Helvetica-Oblique")
          .fontSize(6.8)
          .fillColor(COLORS.muted)
          .text("Candidate list was not recorded for this analysis.", margin + 2, doc.y);
        doc.y += 12;
        return;
      }
      if (candidateList.length === 0) {
        doc
          .font("Helvetica-Oblique")
          .fontSize(6.8)
          .fillColor(COLORS.muted)
          .text("The detector proposed no candidate points.", margin + 2, doc.y);
        doc.y += 12;
        return;
      }
      const cCols = [50, 60, 150, 70, 85, 100]; // 515
      const cHdr = ["Frame", "Time", "Most likely class", "Probability", "pHash jump", "Reported"];
      const drawHeader = () => {
        const y0 = doc.y;
        doc.rect(margin, y0, contentWidth, 12).fill(COLORS.cardBgAlt);
        let x = margin;
        cHdr.forEach((h, i) => {
          doc.font("Helvetica-Bold").fontSize(6.3).fillColor(COLORS.secondary).text(h, x + 4, y0 + 3.2, { width: cCols[i] - 8, lineBreak: false });
          x += cCols[i];
        });
        doc.y = y0 + 12;
      };
      drawHeader();
      candidateList.slice(0, 40).forEach((c, idx) => {
        if (doc.y + 11 > maxContentY) {
          doc.addPage();
          doc.y = 48;
          drawHeader();
        }
        const y0 = doc.y;
        if (idx % 2 === 0) doc.rect(margin, y0, contentWidth, 11).fill(COLORS.cardBg);
        const reported = events.some((ev) => Math.abs((ev.start_frame || 0) - c.frame) <= 1 || Math.abs((ev.end_frame || 0) - c.frame) <= 1);
        const vals = [
          String(c.frame),
          formatTime(c.time),
          getFriendlyEditName(c.top_class === "not_edit" ? "No edit" : c.top_class),
          `${(Number(c.top_prob) * 100).toFixed(0)}%`,
          c.phash != null ? String(c.phash) : "-",
          reported ? "Yes" : "No (below threshold)",
        ];
        let x = margin;
        vals.forEach((v, i) => {
          doc.font("Helvetica").fontSize(6.2).fillColor(COLORS.primary).text(v, x + 4, y0 + 3, { width: cCols[i] - 8, lineBreak: false, ellipsis: true });
          x += cCols[i];
        });
        doc.y = y0 + 11;
      });
      if (candidateList.length > 40) {
        doc.font("Helvetica-Oblique").fontSize(6.3).fillColor(COLORS.muted).text(`... ${candidateList.length - 40} more candidates not shown`, margin + 2, doc.y + 2);
        doc.y += 10;
      }
      doc.y += 8;
    };

    // Helper: Render Scope & Guidance block
    const renderScopeAndGuidance = () => {
      sectionHeading("Scope & Guidance");
      const scopeY = doc.y;
      const scopeH = 58;
      const halfW = (contentWidth - 10) / 2;

      // Box 1: Covers
      doc
        .roundedRect(margin, scopeY, halfW, scopeH, 3)
        .fillAndStroke(COLORS.cardBg, COLORS.border);

      doc
        .fillColor(COLORS.primary)
        .font("Helvetica-Bold")
        .fontSize(7)
        .text("What this check covers", margin + 7, scopeY + 5);

      const covers = [
        "• Direct cuts, same-shot excisions, and deletions",
        "• Inserted foreign segment splices",
        "• Repeated frames, loops, and temporal cloning",
        "• Periodic missing-frame patterns (cadence analysis)",
      ];
      let cY = scopeY + 16;
      covers.forEach((c) => {
        doc.font("Helvetica").fontSize(6.2).fillColor(COLORS.secondary).text(c, margin + 7, cY);
        cY += 9.5;
      });

      // Box 2: Does not cover
      const col2X = margin + halfW + 10;
      doc
        .roundedRect(col2X, scopeY, halfW, scopeH, 3)
        .fillAndStroke(COLORS.cardBg, COLORS.border);

      doc
        .fillColor(COLORS.primary)
        .font("Helvetica-Bold")
        .fontSize(7)
        .text("What this check does not cover", col2X + 7, scopeY + 5);

      const doesNotCover = [
        "• Audio track alteration or audio-video synchronization",
        "• Color grading, lighting changes, or visual filters",
        "• Generative AI inpainting, deepfakes, or synthetic faces",
        "• Re-compression artifacts without temporal motion jumps",
      ];
      let dncY = scopeY + 16;
      doesNotCover.forEach((d) => {
        doc.font("Helvetica").fontSize(6.2).fillColor(COLORS.secondary).text(d, col2X + 7, dncY);
        dncY += 9.5;
      });

      doc.y = scopeY + scopeH + 7;
    };

    // Helper: Render Examiner Sign-Off and Notes block
    const renderSignOffBlock = () => {
      const signY = doc.y;
      const signH = 74;

      doc
        .roundedRect(margin, signY, contentWidth, signH, 4)
        .fillAndStroke(COLORS.cardBg, COLORS.border);

      // Left Column: Requester Details
      const signCol1W = 180;
      doc
        .font("Helvetica-Bold")
        .fontSize(7.2)
        .fillColor(COLORS.primary)
        .text("Requester Details:", margin + 8, signY + 6);

      doc
        .font("Helvetica-Bold")
        .fontSize(6.5)
        .fillColor(COLORS.secondary)
        .text("Requested by: ", margin + 8, signY + 19, { continued: true });
      doc
        .font("Helvetica")
        .fillColor(COLORS.primary)
        .text(summary.requested_by || "Not recorded");

      doc
        .font("Helvetica-Bold")
        .fontSize(6.5)
        .fillColor(COLORS.secondary)
        .text("Case reference: ", margin + 8, signY + 30, { continued: true });
      doc
        .font("Helvetica")
        .fillColor(COLORS.primary)
        .text(summary.case_ref || "Not recorded");

      doc
        .font("Helvetica-Bold")
        .fontSize(6.5)
        .fillColor(COLORS.secondary)
        .text("Submission date: ", margin + 8, signY + 41, { continued: true });
      doc
        .font("Helvetica")
        .fillColor(COLORS.primary)
        .text(formatUtcAndPkt(uploadTimeVal).split(" (")[0]);

      // Center Column: Reviewer Sign-off Lines
      const signCol2X = margin + signCol1W + 12;
      const signCol2W = 160;

      doc
        .font("Helvetica-Bold")
        .fontSize(7.2)
        .fillColor(COLORS.primary)
        .text("Forensic Examiner Sign-off:", signCol2X, signY + 6);

      const signFields = [
        { name: "Reviewed by", y: signY + 20 },
        { name: "Role", y: signY + 33 },
        { name: "Date & Signature", y: signY + 46 },
      ];

      signFields.forEach((sf) => {
        doc
          .font("Helvetica")
          .fontSize(6.5)
          .fillColor(COLORS.secondary)
          .text(`${sf.name}:`, signCol2X, sf.y);

        doc
          .moveTo(signCol2X + 64, sf.y + 6.5)
          .lineTo(signCol2X + signCol2W, sf.y + 6.5)
          .strokeColor(COLORS.borderDark)
          .lineWidth(0.6)
          .stroke();
      });

      // Right Column: Analyst Notes Box
      const notesX = signCol2X + signCol2W + 12;
      const notesW = margin + contentWidth - notesX - 8;
      const notesH = signH - 14;

      doc
        .font("Helvetica-Bold")
        .fontSize(6.8)
        .fillColor(COLORS.primary)
        .text("Analyst Notes:", notesX, signY + 6);

      doc
        .rect(notesX, signY + 16, notesW, notesH - 7)
        .strokeColor(COLORS.borderDark)
        .lineWidth(0.5)
        .stroke();

      doc.y = signY + signH + 6;
    };

    // =========================================================
    // PAGE 1 BOTTOM: FOR CLEAN REPORT -> FITS ON 1 PAGE!
    // FOR EDITED REPORT -> SUMMARY TABLE ON PAGE 1, CARDS ON PAGE 2!
    // =========================================================
    if (isCleanReport) {
      // Clean Report: Render clean box, scope, and sign-off directly on Page 1
      const cleanBoxH = 34;
      const cBoxY = doc.y;
      doc
        .roundedRect(margin, cBoxY, contentWidth, cleanBoxH, 4)
        .fillAndStroke(COLORS.greenBg, COLORS.greenBorder);

      doc
        .fillColor(COLORS.greenText)
        .font("Helvetica-Bold")
        .fontSize(8.5)
        .text("No edits detected at the current sensitivity", margin + 12, cBoxY + 7);

      doc
        .fillColor(COLORS.secondary)
        .font("Helvetica")
        .fontSize(7)
        .text(
          `${NO_EDITS_TEXT} Threshold mode: ${thresholdModeStr}. No edit found at the current sensitivity | Confidence: n/a | Reliability: n/a.`,
          margin + 12,
          cBoxY + 19,
          { width: contentWidth - 24 }
        );

      doc.y = cBoxY + cleanBoxH + 8;

      renderCandidateList();
      renderScopeAndGuidance();
      renderSignOffBlock();
    } else {
      // Edited Report: Render compact Summary Table on Page 1, then proceed to Page 2 for Findings
      sectionHeading("Detected Events Summary");

      const tHeaderY = doc.y;
      const tRowH = 13.5;
      const colWidths = [45, 120, 75, 60, 65, 75, 70]; // Total 510

      // Table Header
      doc
        .rect(margin, tHeaderY, contentWidth, tRowH)
        .fill(COLORS.cardBgAlt);

      const headers = ["Event #", "Type", "Frames", "Timestamp", "Reliability", "Confidence", "Duration"];
      let hX = margin;
      headers.forEach((hTitle, hIdx) => {
        doc
          .font("Helvetica-Bold")
          .fontSize(6.5)
          .fillColor(COLORS.secondary)
          .text(hTitle, hX + 4, tHeaderY + 3.5, { width: colWidths[hIdx] - 8, align: hIdx >= 4 ? "right" : "left" });
        hX += colWidths[hIdx];
      });

      let curTY = tHeaderY + tRowH;
      events.slice(0, 6).forEach((ev, idx) => {
        const bg = idx % 2 === 0 ? COLORS.cardBg : "#ffffff";
        doc.rect(margin, curTY, contentWidth, tRowH).fill(bg);

        const sTime = formatTime(ev.start_time);
        const fRange = ev.start_frame === ev.end_frame ? String(ev.start_frame) : `${ev.start_frame}-${ev.end_frame}`;
        const zStr = classifyConfidence(ev).level;
        const cStr = ev.confidence != null ? `${(normalizeConfidence(ev) * 100).toFixed(0)}%` : "N/A";
        const durVal = ev.duration != null ? `${Number(ev.duration).toFixed(2)} s` : "N/A";

        const rowVals = [
          `#${idx + 1}`,
          getFriendlyEditName(ev.edit_type),
          fRange,
          sTime,
          zStr,
          cStr,
          durVal,
        ];

        let rX = margin;
        rowVals.forEach((val, rIdx) => {
          doc
            .font("Helvetica")
            .fontSize(6.2)
            .fillColor(COLORS.primary)
            .text(val, rX + 4, curTY + 3.5, { width: colWidths[rIdx] - 8, align: rIdx >= 4 ? "right" : "left" });
          rX += colWidths[rIdx];
        });

        curTY += tRowH;
      });

      doc.y = curTY + 6;

      doc
        .font("Helvetica-Oblique")
        .fontSize(6.8)
        .fillColor(COLORS.muted)
        .text("Detailed finding cards with side-by-side evidence frames continue on next page →", margin, doc.y, { align: "right" });

      // =========================================================
      // PAGE 2+: DETAILED FINDINGS CARDS (WIDOW CONTROL)
      // =========================================================
      doc.addPage();
      doc.y = 48;

      sectionHeading("Detailed Findings & Evidence");

      const cardH = 212; // Full card height with two ~215x121 pt thumbnails + detail line

      events.forEach((ev, eIdx) => {
        // Widow control: move entire card to next page if it doesn't fit
        ensureSpace(cardH);

        const cardY = doc.y;
        const conf = classifyConfidence(ev);

        // Card Container
        doc
          .roundedRect(margin, cardY, contentWidth, cardH, 4)
          .fillAndStroke(COLORS.cardBg, COLORS.border);

        // Coloured left bar
        const barColor = conf.level === "High" ? COLORS.redBorder : COLORS.amberBorder;
        doc
          .rect(margin, cardY, 5, cardH)
          .fill(barColor);

        // Number Badge
        const badgeR = 8;
        const badgeX = margin + 17;
        const badgeY = cardY + 14;
        doc
          .save()
          .circle(badgeX, badgeY, badgeR)
          .fill(barColor)
          .fillColor("#ffffff")
          .font("Helvetica-Bold")
          .fontSize(8)
          .text(String(eIdx + 1), badgeX - badgeR, badgeY - 5, { width: badgeR * 2, align: "center" })
          .restore();

        // Title and Timestamps
        const friendlyTitle = getFriendlyEditName(ev.edit_type);
        const sTime = formatTime(ev.start_time);
        const eTime = formatTime(ev.end_time);
        const timeRangeStr =
          ev.start_frame === ev.end_frame
            ? `${sTime} (Frame ${ev.start_frame})`
            : `${sTime} – ${eTime} (Frames ${ev.start_frame}–${ev.end_frame})`;
        const durStr = ev.duration != null ? `Duration: ${Number(ev.duration).toFixed(2)} s` : "";

        doc
          .fillColor(COLORS.primary)
          .font("Helvetica-Bold")
          .fontSize(9.5)
          .text(`${friendlyTitle}`, margin + 30, cardY + 8, { continued: true });

        doc
          .font("Helvetica")
          .fontSize(7.5)
          .fillColor(COLORS.muted)
          .text(`   |   ${timeRangeStr}${durStr ? `   |   ${durStr}` : ""}`);

        // Confidence Pill on upper right
        const pillText = conf.label;
        const pillW = doc.widthOfString(pillText, { fontSize: 6.8, font: "Helvetica-Bold" }) + 10;
        const pillX = margin + contentWidth - pillW - 10;
        const pillY = cardY + 7;
        doc
          .roundedRect(pillX, pillY, pillW, 13, 3)
          .fillAndStroke(conf.bg, conf.color);
        doc
          .fillColor(conf.text)
          .font("Helvetica-Bold")
          .fontSize(6.8)
          .text(pillText, pillX + 5, pillY + 3);

        // Hedged description sentence
        const hedgedText = getHedgedExplanation(ev.edit_type);
        doc
          .fillColor(COLORS.secondary)
          .font("Helvetica")
          .fontSize(7.2)
          .text(hedgedText, margin + 14, cardY + 24, { width: contentWidth - 28 });

        // Detail line: edit type, confidence %, reliability, threshold mode
        doc
          .fillColor(COLORS.primary)
          .font("Helvetica-Bold")
          .fontSize(6.8)
          .text(
            `Edit type: ${friendlyTitle}   |   Confidence: ${(normalizeConfidence(ev) * 100).toFixed(0)}%   |   Reliability: ${conf.level}   |   Threshold mode: ${thresholdModeStr}`,
            margin + 14,
            cardY + 40,
            { width: contentWidth - 28, lineBreak: false, ellipsis: true }
          );

        // Two Larger Evidence Thumbnails (~215x121 pt, 16:9 aspect preserved)
        const thumbW = 215;
        const thumbH = 121;
        const thumb1X = margin + 20;
        const thumb2X = margin + contentWidth - thumbW - 20;
        const thumbY = cardY + 53;

        const ef = ev.extracted_frames || {};
        const beforeInfo = ef.before || ef.before_start || ef.junction;
        const afterInfo = ef.after || ef.after_start || ef.after_end || ef.end;

        const renderLargeThumb = (fInfo, xPos, defaultRole) => {
          doc
            .roundedRect(xPos, thumbY, thumbW, thumbH, 3)
            .fillAndStroke("#0f172a", COLORS.borderDark);

          const imgPath = findFramePath(fInfo);
          if (imgPath) {
            try {
              doc.image(imgPath, xPos + 1, thumbY + 1, {
                fit: [thumbW - 2, thumbH - 2],
                align: "center",
                valign: "center",
              });
            } catch {
              drawPlaceholder(xPos, defaultRole);
            }
          } else {
            drawPlaceholder(xPos, defaultRole);
          }

          // Caption: "Before – frame N – mm:ss.s" or "After – frame N – mm:ss.s"
          const fNum = fInfo?.frame != null ? fInfo.frame : (defaultRole === "Before" ? ev.start_frame : ev.end_frame);
          const fTime = fInfo?.timestamp != null ? formatTime(fInfo.timestamp) : (defaultRole === "Before" ? sTime : eTime);
          const caption = `${defaultRole} – frame ${fNum} – ${fTime}`;

          doc
            .font("Helvetica-Bold")
            .fontSize(6.8)
            .fillColor(COLORS.secondary)
            .text(caption, xPos, thumbY + thumbH + 4, { width: thumbW, align: "center" });
        };

        const drawPlaceholder = (xPos, defaultRole) => {
          doc
            .font("Helvetica")
            .fontSize(7)
            .fillColor(COLORS.muted)
            .text("Evidence frame not archived", xPos, thumbY + thumbH / 2 - 5, { width: thumbW, align: "center" });
        };

        renderLargeThumb(beforeInfo, thumb1X, "Before");
        renderLargeThumb(afterInfo, thumb2X, "After");

        doc.y = cardY + cardH + 9;
      });

      // Thresholds, Scope & Sign-off on final page
      renderCandidateList();
      ensureSpace(160);

      // Thresholds block
      const confBoxY = doc.y;
      const confBoxH = 64;
      doc
        .roundedRect(margin, confBoxY, contentWidth, confBoxH, 3)
        .fillAndStroke(COLORS.cardBg, COLORS.border);

      doc
        .font("Helvetica-Bold")
        .fontSize(7)
        .fillColor(COLORS.primary)
        .text("Classifier Configuration & Forensic Thresholds", margin + 8, confBoxY + 5);

      const confLines = [
        "• Confidence = Stage 2 class probability. Reliability = low if confidence < 50%, else by class (scene cut / insertion: high; repeated segment: medium; same-shot cut, dropped frames, possible edit: low)",
        `• Threshold mode: ${thresholdModeStr} (strict / balanced / sensitive scale the per-class decision thresholds)`,
        `• Active Model Set: ${summary.model_set || "Not recorded"} (${summary.training_data_description || "Not recorded"})`,
      ];
      let cY = confBoxY + 16;
      confLines.forEach((cline) => {
        doc.font("Helvetica").fontSize(6.2).fillColor(COLORS.secondary).text(cline, margin + 8, cY);
        cY += 9.5;
      });
      doc.y = confBoxY + confBoxH + 8;

      renderScopeAndGuidance();
      renderSignOffBlock();
    }

    // =========================================================
    // RUNNING HEADER & FOOTER ON EVERY PAGE
    // =========================================================
    const range = doc.bufferedPageRange();

    for (let pIdx = range.start; pIdx < range.start + range.count; pIdx++) {
      doc.switchToPage(pIdx);

      const savedBottomMargin = doc.page.margins.bottom;
      doc.page.margins.bottom = 0;

      // 1. Top Header Bar (Brand Indigo Bar, 32 pt height)
      doc
        .rect(0, 0, pageWidth, 32)
        .fill(COLORS.brandIndigoDark);

      // VideoGuard Vector Brand Logo: Camera inside rounded rectangle
      const iconX = margin;
      const iconY = 7;
      const iconSize = 18;
      const iconR = 4;

      doc
        .save()
        .roundedRect(iconX, iconY, iconSize, iconSize, iconR)
        .fill(COLORS.brandViolet);

      // Camera body (white rounded rect)
      const camX = iconX + 3.5;
      const camY = iconY + 5;
      const camW = 7.5;
      const camH = 7.5;
      doc
        .roundedRect(camX, camY, camW, camH, 1.2)
        .fill("#ffffff");

      // Camera lens triangle
      doc
        .moveTo(camX + camW + 0.6, camY + 1.8)
        .lineTo(camX + camW + 3.2, camY + 0.5)
        .lineTo(camX + camW + 3.2, camY + camH - 0.5)
        .lineTo(camX + camW + 0.6, camY + camH - 1.8)
        .closePath()
        .fill("#ffffff")
        .restore();

      // Brand Title & Tagline
      doc
        .font("Helvetica-Bold")
        .fontSize(9.5)
        .fillColor("#ffffff")
        .text("VideoGuard", iconX + iconSize + 6, 9.5, { continued: true });
      doc
        .font("Helvetica")
        .fontSize(8)
        .fillColor("#cbd5e1")
        .text("  |  Forensic Video Edit Analysis Report", { lineBreak: false });

      // Header Right: Report ID & Generation Time
      const genShortUtc = formatUtcAndPkt(genDate).split(" (")[0];
      doc
        .font("Helvetica-Bold")
        .fontSize(8)
        .fillColor("#ffffff")
        .text(`Report ID: ${reportId}`, margin, 6.5, { width: contentWidth, align: "right", lineBreak: false });
      doc
        .font("Helvetica")
        .fontSize(6.8)
        .fillColor("#94a3b8")
        .text(`Generated: ${genShortUtc}`, margin, 17, { width: contentWidth, align: "right", lineBreak: false });

      // 2. Footer Divider Line
      doc
        .moveTo(margin, pageHeight - 30)
        .lineTo(margin + contentWidth, pageHeight - 30)
        .strokeColor(COLORS.border)
        .lineWidth(0.5)
        .stroke();

      // Footer Left: Disclaimer
      doc
        .font("Helvetica-Oblique")
        .fontSize(6.5)
        .fillColor(COLORS.muted)
        .text("Experimental analysis - not a legal certificate", margin, pageHeight - 22, { lineBreak: false });

      // Footer Center: First 12 characters of SHA-256
      const shaFooterStr = summary.file_sha256 ? summary.file_sha256.substring(0, 12) : "Not recorded";
      doc
        .font("Courier")
        .fontSize(6.5)
        .fillColor(COLORS.muted)
        .text(`SHA-256: ${shaFooterStr}`, margin, pageHeight - 22, { width: contentWidth, align: "center", lineBreak: false });

      // Footer Right: Page X of Y
      doc
        .font("Helvetica")
        .fontSize(6.5)
        .fillColor(COLORS.muted)
        .text(`Page ${pIdx + 1} of ${range.count}`, margin, pageHeight - 22, { width: contentWidth, align: "right", lineBreak: false });

      doc.page.margins.bottom = savedBottomMargin;
    }

    doc.end();
  });
}
