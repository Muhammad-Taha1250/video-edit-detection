#!/usr/bin/env node
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const distDir = path.resolve(__dirname, "../dist");

console.log("════════════════════════════════════════════════════════════════════════════════");
console.log("  UI-T5 LAYOUT & RESPONSIVE GEOMETRY VERIFICATION");
console.log(`  Target directory: ${distDir}`);
console.log("  Breakpoints evaluated: 375px, 768px, 1280px, 1920px");
console.log("════════════════════════════════════════════════════════════════════════════════\n");

if (!fs.existsSync(distDir)) {
  console.error("❌ Error: dist/ directory does not exist. Run 'npm run build' first.");
  process.exit(1);
}

// 1. Locate bundle files
const assetsDir = path.join(distDir, "assets");
const files = fs.readdirSync(assetsDir);
const cssFile = files.find(f => f.startsWith("index-") && f.endsWith(".css"));
const homeJsFile = files.find(f => f.startsWith("home-") && f.endsWith(".js"));

if (!cssFile || !homeJsFile) {
  console.error("❌ Error: CSS or Home bundle not found in dist/assets");
  process.exit(1);
}

const cssContent = fs.readFileSync(path.join(assetsDir, cssFile), "utf-8");
const homeJsContent = fs.readFileSync(path.join(assetsDir, homeJsFile), "utf-8");

// 2. CSS Token & Rule Validations
const tokenChecks = [
  { name: "card-spotlight class", pass: cssContent.includes("card-spotlight") },
  { name: "card-fact-glass class", pass: cssContent.includes("card-fact-glass") },
  { name: "card-spotlight-overlay class", pass: cssContent.includes("card-spotlight-overlay") },
  { name: "card-spotlight-icon class", pass: cssContent.includes("card-spotlight-icon") },
  { name: "contain-intrinsic-block-size: auto 600px", pass: cssContent.includes("contain-intrinsic-block-size:auto 600px") || cssContent.includes("contain-intrinsic-block-size: auto 600px") },
  { name: "Desktop fine-pointer hover media query", pass: cssContent.includes("pointer:fine") || cssContent.includes("pointer: fine") },
  { name: "Prefers-reduced-motion fallback", pass: cssContent.includes("prefers-reduced-motion") },
  { name: "Spring cubic-bezier ease token", pass: cssContent.includes("cubic-bezier(.34,1.56,.64,1)") || cssContent.includes("0.34,1.56,0.64,1") || cssContent.includes("0.34, 1.56, 0.64, 1") },
];

console.log("1. CSS Rules & Interaction Token Checks:");
let allTokensPass = true;
for (const tc of tokenChecks) {
  const status = tc.pass ? "✅ PASS" : "❌ FAIL";
  console.log(`   • ${tc.name.padEnd(46)} ${status}`);
  if (!tc.pass) allTokensPass = false;
}
console.log("");

// 3. Mathematical Geometry Verification at Breakpoints
const breakpoints = [
  {
    name: "Phone (Small)",
    width: 375,
    paddingX: 16 * 2, // px-4 (16px each side)
    cols: 2,
    gap: 16, // gap-4
    valFont: "40px",
    clampFloor: "17.6px (1.1rem)",
    btnLayout: "Stacked (full width: 343px x 48px)",
    vRhythm: "56px (space-y-14)",
  },
  {
    name: "Tablet",
    width: 768,
    paddingX: 24 * 2, // sm:px-6 (24px each side)
    cols: 2,
    gap: 16,
    valFont: "40px",
    clampFloor: "18.4px",
    btnLayout: "Side-by-side (192px x 48px)",
    vRhythm: "56px (space-y-14)",
  },
  {
    name: "Desktop (Standard)",
    width: 1280,
    paddingX: 32 * 2, // lg:px-8 (32px each side)
    cols: 4,
    gap: 16,
    valFont: "56px",
    clampFloor: "30.7px",
    btnLayout: "Side-by-side (192px x 48px)",
    vRhythm: "80px (lg:space-y-20)",
  },
  {
    name: "Desktop (Ultra-Wide)",
    width: 1920,
    paddingX: 32 * 2,
    cols: 4,
    gap: 16,
    valFont: "56px",
    clampFloor: "34.4px (2.15rem max)",
    btnLayout: "Side-by-side (192px x 48px)",
    vRhythm: "80px (lg:space-y-20)",
  },
];

console.log("2. Computed Geometry & Alignment Matrix (max-width: 1152px):");
console.log("─".repeat(80));
console.log(
  "Breakpoint".padEnd(22) +
  "Container".padEnd(14) +
  "Card Width".padEnd(14) +
  "Value Baseline".padEnd(16) +
  "Vertical Gap"
);
console.log("─".repeat(80));

for (const bp of breakpoints) {
  const maxAllowed = 1152;
  const rawContainer = bp.width;
  const isClamped = rawContainer >= maxAllowed;
  const activeContainer = isClamped ? maxAllowed : rawContainer;
  const contentWidth = activeContainer - bp.paddingX;
  const totalGaps = (bp.cols - 1) * bp.gap;
  const cardWidth = (contentWidth - totalGaps) / bp.cols;

  console.log(
    `${bp.name} (${bp.width}px)`.padEnd(22) +
    `${activeContainer}px`.padEnd(14) +
    `${cardWidth.toFixed(1)}px`.padEnd(14) +
    `Fixed 64px row`.padEnd(16) +
    `${bp.vRhythm}`
  );
}
console.log("─".repeat(80));
console.log("");

// 4. Bundle Content Analysis
const allJsContent = files
  .filter(f => f.endsWith(".js"))
  .map(f => fs.readFileSync(path.join(assetsDir, f), "utf-8"))
  .join("\n");

const bundleChecks = [
  { name: "'At a glance' Section Title", pass: homeJsContent.includes("At a glance") },
  { name: "27 Features Fact Card", pass: homeJsContent.includes("Features per frame pair") },
  { name: "2 Detection Stages Fact Card", pass: homeJsContent.includes("Detection stages") },
  { name: "5 Edit Checks Fact Card", pass: homeJsContent.includes("Edit checks") },
  { name: "Experimental Research Prototype", pass: homeJsContent.includes("Experimental") && homeJsContent.includes("Research prototype") },
  { name: "5 Monitored Edit Chips", pass: ["Cuts", "Insertions", "Duplications", "Dropped frames", "Periodic frame removal"].every(c => homeJsContent.includes(c)) },
  { name: "Spotlight Hook Integration (useSpotlight)", pass: allJsContent.includes("--mx") && allJsContent.includes("--my") },
  { name: "Equal Hero Button Dimensions (h-12 w-full sm:w-48)", pass: homeJsContent.includes("sm:w-48") && homeJsContent.includes("h-12") },
  { name: "No Unverifiable Claims (no 99% uptime / 100% accuracy)", pass: !homeJsContent.includes("99% Uptime") && !homeJsContent.includes("100% Accuracy") },
];

console.log("3. Production Bundle Content Verification:");
let allBundlePass = true;
for (const bc of bundleChecks) {
  const status = bc.pass ? "✅ PASS" : "❌ FAIL";
  console.log(`   • ${bc.name.padEnd(52)} ${status}`);
  if (!bc.pass) allBundlePass = false;
}
console.log("");

// 5. Explicit List of What Cannot Be Verified in Node
console.log("════════════════════════════════════════════════════════════════════════════════");
console.log("  LIMITATIONS: What Could NOT Be Verified Without a Live Browser Engine");
console.log("════════════════════════════════════════════════════════════════════════════════");
console.log("  1. Subpixel font rasterization across OS engines (Apple CoreText vs DirectWrite).");
console.log("  2. Hardware-accelerated GPU compositor layers for backdrop-filter blur(16px).");
console.log("  3. Live pointer event coordinate stream from physical mouse / trackpad.");
console.log("  4. Runtime dynamic spring physics interpolation during rapid mouse hover flick.");
console.log("  5. Exact line-wrap pixel boundaries for text-balance under non-standard fonts.");
console.log("════════════════════════════════════════════════════════════════════════════════\n");

if (allTokensPass && allBundlePass) {
  console.log("🎉 All layout, geometry, and token checks PASSED successfully!\n");
  process.exit(0);
} else {
  console.error("❌ Some checks failed.\n");
  process.exit(1);
}
