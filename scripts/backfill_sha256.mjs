#!/usr/bin/env node
/**
 * scripts/backfill_sha256.mjs
 * Hashes files in server/uploads for videos rows with NULL file_sha256 where the file exists on disk.
 * Prints how many were updated.
 */

import fs from "fs";
import path from "path";
import crypto from "crypto";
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

async function backfill() {
  const conn = await mysql.createConnection({
    host: process.env.DB_HOST || "localhost",
    user: process.env.DB_USER || "root",
    password: process.env.DB_PASSWORD || "",
    database: process.env.DB_NAME || "video_edit_detection",
  });

  try {
    const [rows] = await conn.query(
      "SELECT video_id, filename, file_path FROM videos WHERE file_sha256 IS NULL"
    );

    console.log(`Found ${rows.length} rows with NULL file_sha256.`);
    let updatedCount = 0;

    for (const row of rows) {
      let resolvedPath = row.file_path;
      if (!resolvedPath || !fs.existsSync(resolvedPath)) {
        // Fallback: look directly in server/uploads/<basename>
        const fallback = path.resolve(__dirname, "../server/uploads", path.basename(resolvedPath || row.filename));
        if (fs.existsSync(fallback)) {
          resolvedPath = fallback;
        } else {
          continue;
        }
      }

      const fileBuffer = fs.readFileSync(resolvedPath);
      const hash = crypto.createHash("sha256").update(fileBuffer).digest("hex");

      await conn.query("UPDATE videos SET file_sha256 = ? WHERE video_id = ?", [hash, row.video_id]);
      updatedCount++;
      console.log(`Updated video_id ${row.video_id} (${row.filename}): ${hash.substring(0, 16)}...`);
    }

    console.log(`\nBackfill complete: ${updatedCount} rows updated.`);
  } finally {
    await conn.end();
  }
}

backfill().catch((err) => {
  console.error("Backfill failed:", err);
  process.exit(1);
});
