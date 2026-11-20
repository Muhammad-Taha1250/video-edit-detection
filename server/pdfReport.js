// ==========================================================
// VideoGuard - PDF Report Generator
// Generates publication-grade, human-readable forensic reports.
// ==========================================================

import PDFDocument from "pdfkit";
import path from "path";
import fs from "fs";

/**
 * Brand color palette matching the VideoGuard UI
 */
const COLORS = {
  primary: "#0f172a", // slate-900
  secondary: "#334155", // slate-700
  muted: "#64748b", // slate-500
  border: "#e2e8f0", // slate-200
  borderDark: "#cbd5e1", // slate-300
  cardBg: "#f8fafc", // slate-50
  cardBgAlt: "#f1f5f9", // slate-100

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
 * Maps edit type to friendly label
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
    default:
      return type ? type.replace(/_/g, " ") : "Unclassified edit";
  }
}

/**
 * Returns a plain language explanation for the edit type
 */
function getEditExplanation(type) {
  const norm = (type || "").toLowerCase().trim();
  switch (norm) {
    case "insertion":
      return "A foreign scene segment was spliced into the footage before the original host scene resumes.";
    case "duplication":
      return "A sequence of frames is repeated or held, indicating temporal looping or cloned frames.";
    case "scene_cut":
      return "An abrupt camera transition between two distinct scenes or perspectives.";
    case "deletion":
      return "A sudden jump within the same camera shot, indicating footage was excised or removed.";
    case "frame_drop":
      return "A sequence of dropped or skipped frames causing unnatural stutter or timing discontinuity.";
    default:
      return "A temporal anomaly was detected at this location in the video timeline.";
  }
}

/**
 * Classifies confidence based on evidence_z and confidence score
 * High = evidence_z >= 15
 * Low = evidence_z < 15 and score < 0.5
 * Medium = the rest
 */
export function classifyConfidence(ev) {
  const z = ev.evidence_z != null ? Number(ev.evidence_z) : 0;
  const score = ev.confidence != null ? Number(ev.confidence) : 0;

  if (z >= 15) {
    return { level: "High", label: "High confidence", color: COLORS.redBorder, text: COLORS.redText, bg: COLORS.redBg };
  } else if (z < 15 && score < 0.5) {
    return { level: "Low", label: "Manual review needed", color: COLORS.amberBorder, text: COLORS.amberText, bg: COLORS.amberBg };
  } else {
    return { level: "Medium", label: "Medium confidence", color: COLORS.amberBorder, text: COLORS.amberText, bg: COLORS.amberBg };
  }
}

/**
 * Formats time in seconds as mm:ss.s
 */
function formatTime(seconds) {
  if (seconds == null || isNaN(seconds)) return "00:00.0";
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  const mm = String(mins).padStart(2, "0");
  const ss = secs.toFixed(1).padStart(4, "0");
  return `${mm}:${ss}`;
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
 * Locates an extracted frame on disk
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
    }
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
      margins: { top: 40, bottom: 25, left: 40, right: 40 },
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
    const year = new Date().getFullYear();
    const reportId = `VG-${year}-${String(videoId).padStart(6, "0")}`;

    const pageWidth = 595.28;
    const pageHeight = 841.89;
    const margin = 40;
    const contentWidth = pageWidth - 2 * margin; // 515.28 pt

    // Determine Overall Verdict
    let hasHigh = false;
    let hasEvents = events.length > 0;
    for (const ev of events) {
      const conf = classifyConfidence(ev);
      if (conf.level === "High") {
        hasHigh = true;
        break;
      }
    }

    const cadenceDetected = Boolean(cadence && cadence.detected);

    let verdictStatus = "clean"; // "edits_detected" | "possible_edits" | "clean"
    if (hasHigh) {
      verdictStatus = "edits_detected";
    } else if (hasEvents) {
      verdictStatus = "possible_edits";
    } else if (cadenceDetected) {
      verdictStatus = "possible_edits";
    }

    // ─────────────────────────────────────────────────────────
    // 1. TOP VERDICT BANNER (Primary)
    // ─────────────────────────────────────────────────────────
    doc.y = 56; // Below running header

    const bannerH = 48;
    const bannerY = doc.y;

    let bannerBg, bannerBorder, bannerTitleColor, bannerTitle, bannerSub;

    if (verdictStatus === "edits_detected") {
      bannerBg = COLORS.redBg;
      bannerBorder = COLORS.redBorder;
      bannerTitleColor = COLORS.redText;
      bannerTitle = "EDITS DETECTED";
      bannerSub = "One or more high-confidence manipulated segments were detected in this video.";
    } else if (verdictStatus === "possible_edits") {
      bannerBg = COLORS.amberBg;
      bannerBorder = COLORS.amberBorder;
      bannerTitleColor = COLORS.amberText;
      bannerTitle = "POSSIBLE EDITS - MANUAL REVIEW NEEDED";
      if (!hasEvents && cadenceDetected) {
        bannerSub = "No cuts, insertions or repeated segments were found, but the missing-frame check flagged this video";
      } else {
        bannerSub = "Potential temporal edit anomalies were detected that require manual expert review.";
      }
    } else {
      bannerBg = COLORS.greenBg;
      bannerBorder = COLORS.greenBorder;
      bannerTitleColor = COLORS.greenText;
      bannerTitle = "NO EDITS DETECTED";
      bannerSub = "No splices, insertions, duplicated frames, or dropped frame segments were detected.";
    }

    doc
      .roundedRect(margin, bannerY, contentWidth, bannerH, 6)
      .fillAndStroke(bannerBg, bannerBorder);

    // Draw vector icon inside banner
    if (verdictStatus === "clean") {
      // Circle with checkmark
      const chkX = margin + 14;
      const chkY = bannerY + 11;
      doc
        .save()
        .circle(chkX + 7, chkY + 7, 7.5)
        .fill(COLORS.greenBorder)
        .lineWidth(1.6)
        .strokeColor("#ffffff")
        .moveTo(chkX + 3.5, chkY + 7)
        .lineTo(chkX + 6, chkY + 9.5)
        .lineTo(chkX + 11, chkY + 4.5)
        .stroke()
        .restore();
    } else {
      // Triangle with exclamation mark
      const triX = margin + 14;
      const triY = bannerY + 10;
      doc
        .save()
        .polygon([triX, triY + 14], [triX + 8, triY], [triX + 16, triY + 14])
        .fill(bannerBorder)
        .rect(triX + 7.1, triY + 4.5, 1.8, 5)
        .fill("#ffffff")
        .circle(triX + 8, triY + 11.5, 1)
        .fill("#ffffff")
        .restore();
    }

    doc
      .fillColor(bannerTitleColor)
      .font("Helvetica-Bold")
      .fontSize(13.5)
      .text(bannerTitle, margin + 38, bannerY + 10.5);

    doc
      .fillColor(COLORS.secondary)
      .font("Helvetica")
      .fontSize(8.5)
      .text(bannerSub, margin + 38, bannerY + 28);

    doc.y = bannerY + bannerH + 8;

    // ─────────────────────────────────────────────────────────
    // 1b. OPTIONAL SECOND BANNER: Cadence (Periodic Frame Drops)
    // ─────────────────────────────────────────────────────────
    if (cadenceDetected) {
      const cadH = 34;
      const cadY = doc.y;

      doc
        .roundedRect(margin, cadY, contentWidth, cadH, 5)
        .fillAndStroke(COLORS.amberBg, COLORS.amberBorder);

      // Warning icon for cadence
      const cadIconX = margin + 14;
      const cadIconY = cadY + 8;
      doc
        .save()
        .polygon([cadIconX, cadIconY + 13], [cadIconX + 7.5, cadIconY], [cadIconX + 15, cadIconY + 13])
        .fill(COLORS.amberBorder)
        .rect(cadIconX + 6.6, cadIconY + 4.2, 1.8, 4.2)
        .fill("#ffffff")
        .circle(cadIconX + 7.5, cadIconY + 10.5, 0.9)
        .fill("#ffffff")
        .restore();

      const periodStr = cadence.period_frames ? ` (period: ${cadence.period_frames} frames)` : "";
      doc
        .fillColor(COLORS.amberText)
        .font("Helvetica-Bold")
        .fontSize(10)
        .text(`Regular missing-frame pattern found${periodStr}`, margin + 36, cadY + 7);

      doc
        .fillColor(COLORS.secondary)
        .font("Helvetica")
        .fontSize(8)
        .text("Cadence analysis indicates cyclical frame removal or temporal resampling across the video.", margin + 36, cadY + 20);

      doc.y = cadY + cadH + 10;
    } else {
      doc.y += 2;
    }

    // ─────────────────────────────────────────────────────────
    // 2. CASE DETAILS TABLE
    // ─────────────────────────────────────────────────────────
    const sectionTitle = (title) => {
      doc
        .fillColor(COLORS.primary)
        .font("Helvetica-Bold")
        .fontSize(10.5)
        .text(title, margin, doc.y);
      doc.y += 4;
    };

    sectionTitle("Case & Video Metadata");

    const tableStartY = doc.y;
    const rowH = 16.5;
    const standardRows = 5;
    const fullWidthRows = 2; // Model set & training, SHA-256
    const tableRows = standardRows + fullWidthRows;
    const tableH = rowH * tableRows;

    // Table container background & border
    doc
      .roundedRect(margin, tableStartY, contentWidth, tableH, 4)
      .fillAndStroke(COLORS.cardBg, COLORS.border);

    // Inner horizontal dividing lines
    for (let r = 1; r < tableRows; r++) {
      doc
        .moveTo(margin, tableStartY + r * rowH)
        .lineTo(margin + contentWidth, tableStartY + r * rowH)
        .strokeColor(COLORS.border)
        .lineWidth(0.5)
        .stroke();
    }
    // Mid column divider (for standard rows only)
    const midX = margin + contentWidth / 2;
    doc
      .moveTo(midX, tableStartY)
      .lineTo(midX, tableStartY + standardRows * rowH)
      .strokeColor(COLORS.border)
      .lineWidth(0.5)
      .stroke();

    const formatDateStr = (dStr) => {
      if (!dStr) return "Not recorded";
      try {
        const d = new Date(dStr);
        if (isNaN(d.getTime())) return String(dStr);
        return d.toUTCString().replace("GMT", "UTC");
      } catch {
        return String(dStr);
      }
    };

    const formatResolution = () => {
      if (summary.resolution && summary.resolution !== "Not recorded") return String(summary.resolution);
      return "Not recorded";
    };

    const leftFields = [
      ["Requested by", summary.requested_by || "Not recorded"],
      ["Organization / case reference", summary.case_ref || "Not recorded"],
      ["Request date & time", formatDateStr(summary.analysis_date || summary.upload_date)],
      ["File name", summary.filename || "Not recorded"],
      ["File size", formatFileSize(summary.file_size)],
    ];

    const rightFields = [
      ["Duration", summary.duration != null ? `${Number(summary.duration).toFixed(2)} s (${formatTime(summary.duration)})` : "Not recorded"],
      ["Resolution", formatResolution()],
      ["Frame rate", summary.fps != null ? `${Number(summary.fps).toFixed(2)} fps` : "Not recorded"],
      ["Analysis date", formatDateStr(summary.analysis_date)],
      ["System version", "VideoGuard 3.0"],
    ];

    const col1KeyW = 115;
    const col2KeyW = 95;

    for (let i = 0; i < standardRows; i++) {
      const curY = tableStartY + i * rowH + 3.5;

      // Left Column
      const [lKey, lVal] = leftFields[i];
      doc
        .font("Helvetica-Bold")
        .fontSize(7.5)
        .fillColor(COLORS.secondary)
        .text(lKey, margin + 8, curY, { width: col1KeyW, lineBreak: false });

      doc
        .font("Helvetica")
        .fontSize(7.5)
        .fillColor(COLORS.primary)
        .text(String(lVal), margin + 8 + col1KeyW, curY, { width: midX - (margin + 8 + col1KeyW) - 6, lineBreak: false, ellipsis: true });

      // Right Column
      const [rKey, rVal] = rightFields[i];
      doc
        .font("Helvetica-Bold")
        .fontSize(7.5)
        .fillColor(COLORS.secondary)
        .text(rKey, midX + 8, curY, { width: col2KeyW, lineBreak: false });

      doc
        .font("Helvetica")
        .fontSize(7.5)
        .fillColor(COLORS.primary)
        .text(String(rVal), midX + 8 + col2KeyW, curY, { width: margin + contentWidth - (midX + 8 + col2KeyW) - 6, lineBreak: false, ellipsis: true });
    }

    // Row 6: Model set & training description (Full width)
    const row6Y = tableStartY + standardRows * rowH + 3.5;
    doc
      .font("Helvetica-Bold")
      .fontSize(7.5)
      .fillColor(COLORS.secondary)
      .text("Model set & training", margin + 8, row6Y, { width: col1KeyW, lineBreak: false });

    const modelDesc = `${summary.model_set || "final_v3"} (${summary.training_data_description || "standard"})`;
    doc
      .font("Helvetica")
      .fontSize(7.5)
      .fillColor(COLORS.primary)
      .text(modelDesc, margin + 8 + col1KeyW, row6Y, { width: contentWidth - col1KeyW - 16, lineBreak: false, ellipsis: true });

    // Row 7: SHA-256 (Full width, Monospace)
    const row7Y = tableStartY + (standardRows + 1) * rowH + 3.5;
    doc
      .font("Helvetica-Bold")
      .fontSize(7.5)
      .fillColor(COLORS.secondary)
      .text("SHA-256", margin + 8, row7Y, { width: col1KeyW, lineBreak: false });

    const shaVal = summary.file_sha256 || "Not recorded";
    if (shaVal !== "Not recorded") {
      doc
        .font("Courier")
        .fontSize(7.5)
        .fillColor(COLORS.primary)
        .text(shaVal, margin + 8 + col1KeyW, row7Y + 0.5, { width: contentWidth - col1KeyW - 16, lineBreak: false });
    } else {
      doc
        .font("Helvetica")
        .fontSize(7.5)
        .fillColor(COLORS.primary)
        .text("Not recorded", margin + 8 + col1KeyW, row7Y, { width: contentWidth - col1KeyW - 16, lineBreak: false });
    }

    doc.y = tableStartY + tableH + 10;

    // ─────────────────────────────────────────────────────────
    // 3. HORIZONTAL TIMELINE BAR
    // ─────────────────────────────────────────────────────────
    sectionTitle("Video Timeline Overview");

    const totalDur = summary.duration || (events.length > 0 ? Math.max(...events.map((e) => e.end_time || 0)) : 10) || 10;
    const timelineY = doc.y;
    const timelineH = 13;

    // Background track
    doc
      .roundedRect(margin, timelineY, contentWidth, timelineH, 3)
      .fillAndStroke(COLORS.cardBgAlt, COLORS.borderDark);

    // Event markers
    events.forEach((ev) => {
      const conf = classifyConfidence(ev);
      const sT = Math.max(0, ev.start_time || 0);
      const eT = Math.max(sT, ev.end_time != null ? ev.end_time : sT);

      const xS = margin + (sT / totalDur) * contentWidth;
      const xE = margin + (eT / totalDur) * contentWidth;
      const segW = Math.max(4.5, xE - xS);

      const fillColor = conf.level === "High" ? COLORS.redBorder : COLORS.amberBorder;
      doc
        .roundedRect(Math.min(margin + contentWidth - segW, Math.max(margin, xS)), timelineY, segW, timelineH, 2)
        .fill(fillColor);
    });

    // Time ticks under timeline
    const ticksY = timelineY + timelineH;
    const numTicks = 5;
    for (let tIdx = 0; tIdx <= numTicks; tIdx++) {
      const frac = tIdx / numTicks;
      const tickX = margin + frac * contentWidth;
      const tVal = frac * totalDur;

      doc
        .moveTo(tickX, ticksY)
        .lineTo(tickX, ticksY + 3)
        .strokeColor(COLORS.muted)
        .lineWidth(0.5)
        .stroke();

      const tLabel = formatTime(tVal);
      const lblAlign = tIdx === 0 ? "left" : tIdx === numTicks ? "right" : "center";
      const lblX = tIdx === 0 ? tickX : tIdx === numTicks ? tickX - 40 : tickX - 20;

      doc
        .font("Helvetica")
        .fontSize(6.5)
        .fillColor(COLORS.muted)
        .text(tLabel, lblX, ticksY + 3.5, { width: 40, align: lblAlign });
    }

    // Legend
    const legendY = ticksY + 15;
    doc
      .rect(margin, legendY + 1, 7.5, 7.5)
      .fill(COLORS.redBorder);
    doc
      .font("Helvetica")
      .fontSize(7)
      .fillColor(COLORS.secondary)
      .text("High confidence edit", margin + 11, legendY + 1.5);

    doc
      .rect(margin + 110, legendY + 1, 7.5, 7.5)
      .fill(COLORS.amberBorder);
    doc
      .font("Helvetica")
      .fontSize(7)
      .fillColor(COLORS.secondary)
      .text("Manual review needed / Medium", margin + 121, legendY + 1.5);

    doc.y = legendY + 16;

    // ─────────────────────────────────────────────────────────
    // 4. "WHAT WE FOUND" (Plain language, NO numerical scores)
    // ─────────────────────────────────────────────────────────
    sectionTitle("What We Found");

    if (events.length === 0) {
      const cleanBoxH = 46;
      const boxY = doc.y;
      doc
        .roundedRect(margin, boxY, contentWidth, cleanBoxH, 5)
        .fillAndStroke(COLORS.greenBg, COLORS.greenBorder);

      doc
        .fillColor(COLORS.greenText)
        .font("Helvetica-Bold")
        .fontSize(9.5)
        .text("No edited segment was found", margin + 14, boxY + 10);

      doc
        .fillColor(COLORS.secondary)
        .font("Helvetica")
        .fontSize(8)
        .text(
          "The video timeline exhibits continuous temporal motion without sudden cut junctions, duplicated frames, or inserted material.",
          margin + 14,
          boxY + 25,
          { width: contentWidth - 28 }
        );

      doc.y = boxY + cleanBoxH + 10;
    } else {
      for (let eIdx = 0; eIdx < events.length; eIdx++) {
        const ev = events[eIdx];
        const conf = classifyConfidence(ev);

        // Check if block fits on current page (need ~80 pt); if not, add new page
        if (doc.y > pageHeight - 130) {
          doc.addPage();
          doc.y = 56;
        }

        const blockY = doc.y;
        const blockH = 70;

        // Background box
        doc
          .roundedRect(margin, blockY, contentWidth, blockH, 4)
          .fillAndStroke(COLORS.cardBg, COLORS.border);

        // Coloured left bar
        const barColor = conf.level === "High" ? COLORS.redBorder : COLORS.amberBorder;
        doc
          .rect(margin, blockY, 4.5, blockH)
          .fill(barColor);

        // Header line: Friendly title + time range + frame range
        const friendlyTitle = getFriendlyEditName(ev.edit_type);
        const sTime = formatTime(ev.start_time);
        const eTime = formatTime(ev.end_time);
        const timeRangeStr = ev.start_frame === ev.end_frame ? `${sTime} (Frame ${ev.start_frame})` : `${sTime} - ${eTime} (Frames ${ev.start_frame} - ${ev.end_frame})`;

        doc
          .fillColor(COLORS.primary)
          .font("Helvetica-Bold")
          .fontSize(9)
          .text(`${eIdx + 1}. ${friendlyTitle}`, margin + 12, blockY + 7, { continued: true });

        doc
          .font("Helvetica")
          .fontSize(8)
          .fillColor(COLORS.muted)
          .text(`   |   ${timeRangeStr}`);

        // Explanatory sentence (plain language)
        const explText = getEditExplanation(ev.edit_type);
        doc
          .fillColor(COLORS.secondary)
          .font("Helvetica")
          .fontSize(7.5)
          .text(explText, margin + 12, blockY + 22, { width: 335 });

        // Confidence badge (no scores!)
        const badgeText = conf.label; // "High confidence", "Medium confidence", or "Manual review needed"
        const badgeBg = conf.bg;
        const badgeBorder = conf.color;
        const badgeTextColor = conf.text;

        const badgeW = doc.widthOfString(badgeText, { fontSize: 7, font: "Helvetica-Bold" }) + 10;
        const badgeX = margin + 12;
        const badgeY = blockY + 49;

        doc
          .roundedRect(badgeX, badgeY, badgeW, 14, 3)
          .fillAndStroke(badgeBg, badgeBorder);

        doc
          .fillColor(badgeTextColor)
          .font("Helvetica-Bold")
          .fontSize(7)
          .text(badgeText, badgeX + 5, badgeY + 3.5);

        // Two Evidence Thumbnails (Before & After frames)
        const ef = ev.extracted_frames || {};
        const beforeInfo = ef.before || ef.before_start || ef.junction;
        const afterInfo = ef.after || ef.after_start || ef.after_end || ef.end;

        const thumbW = 70;
        const thumbH = 44;
        const thumb1X = margin + contentWidth - 2 * thumbW - 20;
        const thumb2X = margin + contentWidth - thumbW - 10;
        const thumbY = blockY + 11;

        const renderThumb = (fInfo, xPos, labelFallback) => {
          // Dark background box
          doc
            .roundedRect(xPos, thumbY, thumbW, thumbH, 2)
            .fillAndStroke("#0f172a", COLORS.borderDark);

          const imgPath = findFramePath(fInfo);
          if (imgPath) {
            try {
              doc.image(imgPath, xPos, thumbY, {
                fit: [thumbW, thumbH],
                align: "center",
                valign: "center",
              });
            } catch {
              drawPlaceholderText(xPos, labelFallback);
            }
          } else {
            drawPlaceholderText(xPos, labelFallback);
          }

          const frameNum = fInfo?.frame != null ? `Frame ${fInfo.frame}` : labelFallback;
          doc
            .font("Helvetica")
            .fontSize(6.5)
            .fillColor(COLORS.muted)
            .text(frameNum, xPos, thumbY + thumbH + 2, { width: thumbW, align: "center" });
        };

        const drawPlaceholderText = (xPos, label) => {
          doc
            .font("Helvetica")
            .fontSize(6.5)
            .fillColor(COLORS.muted)
            .text(label, xPos, thumbY + 18, { width: thumbW, align: "center" });
        };

        renderThumb(beforeInfo, thumb1X, "Before");
        renderThumb(afterInfo, thumb2X, "After");

        doc.y = blockY + blockH + 6;
      }
    }

    doc.y += 4;

    // ─────────────────────────────────────────────────────────
    // 5. SCOPE & HOW TO READ THIS REPORT
    // ─────────────────────────────────────────────────────────
    if (doc.y > pageHeight - 190) {
      doc.addPage();
      doc.y = 56;
    }

    sectionTitle("Scope & Guidance");

    const scopeBoxY = doc.y;
    const scopeBoxH = 82;
    const colW = (contentWidth - 12) / 2;

    // Box 1: Covers
    doc
      .roundedRect(margin, scopeBoxY, colW, scopeBoxH, 4)
      .fillAndStroke(COLORS.cardBg, COLORS.border);

    doc
      .fillColor(COLORS.primary)
      .font("Helvetica-Bold")
      .fontSize(8)
      .text("What this check covers", margin + 8, scopeBoxY + 7);

    const coversList = [
      "- Cuts (direct scene changes and same-shot deletions)",
      "- Segment insertions (foreign clip splices)",
      "- Repeated segments (frame duplication and loops)",
      "- Dropped frames (bursts of skipped frames)",
      "- Regular frame removal (periodic motion cadence)",
    ];
    let listY = scopeBoxY + 20;
    coversList.forEach((item) => {
      doc
        .font("Helvetica")
        .fontSize(7)
        .fillColor(COLORS.secondary)
        .text(item, margin + 8, listY);
      listY += 11;
    });

    // Box 2: Does not cover
    const col2X = margin + colW + 12;
    doc
      .roundedRect(col2X, scopeBoxY, colW, scopeBoxH, 4)
      .fillAndStroke(COLORS.cardBg, COLORS.border);

    doc
      .fillColor(COLORS.primary)
      .font("Helvetica-Bold")
      .fontSize(8)
      .text("What it does not cover", col2X + 8, scopeBoxY + 7);

    const notCoversList = [
      "- Audio track alteration or silence edits",
      "- Color grading, lighting changes, or filters",
      "- Reverse playback without temporal discontinuities",
      "- AI-generated deepfakes / synthetic face swaps",
      "- Edits that leave no visible temporal motion jump",
    ];
    listY = scopeBoxY + 20;
    notCoversList.forEach((item) => {
      doc
        .font("Helvetica")
        .fontSize(7)
        .fillColor(COLORS.secondary)
        .text(item, col2X + 8, listY);
      listY += 11;
    });

    doc.y = scopeBoxY + scopeBoxH + 6;

    // How to Read this Report (4 Bullets)
    const bulletsBoxY = doc.y;
    const bulletsBoxH = 48;

    doc
      .roundedRect(margin, bulletsBoxY, contentWidth, bulletsBoxH, 4)
      .fillAndStroke(COLORS.cardBg, COLORS.border);

    doc
      .fillColor(COLORS.primary)
      .font("Helvetica-Bold")
      .fontSize(8)
      .text("How to read this report", margin + 8, bulletsBoxY + 5.5);

    const bullets = [
      "1. Not detecting an edit does not prove the video is authentic; detecting one is an indication that needs human review.",
      "2. High confidence indicates strong mathematical and visual evidence of a temporal jump or content manipulation.",
      "3. Manual review needed flags subtle discontinuities that may stem from natural camera motion or compression artifacts.",
      "4. All flagged timestamps and evidence frames should be cross-examined against original unedited source material.",
    ];

    let bY = bulletsBoxY + 16.5;
    bullets.forEach((bText) => {
      doc
        .font("Helvetica")
        .fontSize(6.8)
        .fillColor(COLORS.secondary)
        .text(bText, margin + 8, bY, { width: contentWidth - 16 });
      bY += 7.2;
    });

    doc.y = bulletsBoxY + bulletsBoxH + 8;

    // ─────────────────────────────────────────────────────────
    // 6. SIGN-OFF BLOCK WITH BLANK LINES
    // ─────────────────────────────────────────────────────────
    if (doc.y > pageHeight - 85) {
      doc.addPage();
      doc.y = 56;
    }

    sectionTitle("Analyst Review & Verification");

    const signY = doc.y;
    const signH = 36;

    doc
      .roundedRect(margin, signY, contentWidth, signH, 4)
      .fillAndStroke(COLORS.cardBg, COLORS.border);

    const signFieldW = (contentWidth - 40) / 4;
    const signFields = ["Reviewed by", "Role", "Date", "Signature"];

    signFields.forEach((fName, idx) => {
      const fX = margin + 10 + idx * (signFieldW + 6);
      doc
        .font("Helvetica-Bold")
        .fontSize(7)
        .fillColor(COLORS.secondary)
        .text(`${fName}:`, fX, signY + 6);

      // Blank line
      doc
        .moveTo(fX, signY + 25)
        .lineTo(fX + signFieldW - 4, signY + 25)
        .strokeColor(COLORS.borderDark)
        .lineWidth(0.8)
        .stroke();
    });

    // ─────────────────────────────────────────────────────────
    // 7. RUNNING HEADERS & FOOTERS ON ALL PAGES
    // ─────────────────────────────────────────────────────────
    const range = doc.bufferedPageRange();

    for (let pIdx = range.start; pIdx < range.start + range.count; pIdx++) {
      doc.switchToPage(pIdx);

      // Temporarily clear bottom margin so footer text does not trigger auto-page-add
      const savedBottomMargin = doc.page.margins.bottom;
      doc.page.margins.bottom = 0;

      // Header
      doc
        .font("Helvetica-Bold")
        .fontSize(8.5)
        .fillColor(COLORS.primary)
        .text("VideoGuard - Video Edit Analysis Report", margin, 32, { lineBreak: false });

      doc
        .font("Helvetica-Bold")
        .fontSize(8.5)
        .fillColor(COLORS.secondary)
        .text(`Report ID: ${reportId}`, margin, 32, { width: contentWidth, align: "right", lineBreak: false });

      doc
        .moveTo(margin, 44)
        .lineTo(margin + contentWidth, 44)
        .strokeColor(COLORS.border)
        .lineWidth(0.75)
        .stroke();

      // Footer divider line
      doc
        .moveTo(margin, pageHeight - 34)
        .lineTo(margin + contentWidth, pageHeight - 34)
        .strokeColor(COLORS.border)
        .lineWidth(0.75)
        .stroke();

      // Footer Left
      doc
        .font("Helvetica-Oblique")
        .fontSize(7)
        .fillColor(COLORS.muted)
        .text("Experimental analysis - not a legal certificate", margin, pageHeight - 26, { lineBreak: false });

      // Footer Center: SHA-256 (first 12 chars)
      const shaStr = summary.file_sha256 ? `${summary.file_sha256.substring(0, 12)}...` : "Not recorded";
      doc
        .font("Helvetica")
        .fontSize(7)
        .fillColor(COLORS.muted)
        .text(`SHA-256: ${shaStr}`, margin, pageHeight - 26, { width: contentWidth, align: "center", lineBreak: false });

      // Footer Right: Page x of y
      doc
        .font("Helvetica")
        .fontSize(7)
        .fillColor(COLORS.muted)
        .text(`Page ${pIdx + 1} of ${range.count}`, margin, pageHeight - 26, { width: contentWidth, align: "right", lineBreak: false });

      doc.page.margins.bottom = savedBottomMargin;
    }

    doc.end();
  });
}
