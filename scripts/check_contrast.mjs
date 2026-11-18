#!/usr/bin/env node
/**
 * scripts/check_contrast.mjs
 * Reads src/styles/theme.css, extracts colour tokens, and checks WCAG AA
 * contrast ratios for key foreground/background pairs in both light and dark modes.
 *
 * Usage:  node scripts/check_contrast.mjs
 * Output: table of pairs → ratios → pass/fail (4.5:1 normal, 3:1 large text)
 *
 * Node only — not run in a browser.
 */

import { readFileSync } from "fs";
import { resolve, dirname } from "path";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const cssPath = resolve(__dirname, "../src/styles/theme.css");
const css = readFileSync(cssPath, "utf8");

// ── Parse CSS variable blocks ─────────────────────────────────────────────────
function parseVarBlock(cssText) {
  const vars = {};
  for (const [, name, val] of cssText.matchAll(/--([a-zA-Z0-9_-]+)\s*:\s*([^;]+);/g)) {
    vars[`--${name}`] = val.trim();
  }
  return vars;
}

// Extract :root block
const rootMatch = css.match(/:root\s*\{([^}]+)\}/s);
const darkMatch  = css.match(/\.dark\s*\{([^}]+)\}/s);
const rootVars = rootMatch ? parseVarBlock(rootMatch[1]) : {};
const darkVars = darkMatch ? parseVarBlock(darkMatch[1]) : {};

// Merge: dark overrides root
const lightTheme = { ...rootVars };
const darkTheme  = { ...rootVars, ...darkVars };

// Resolve a var(--x) reference chain (max depth 5)
function resolveVar(val, vars, depth = 0) {
  if (depth > 5) return val;
  const m = val.match(/^var\((--.+?)\)$/);
  if (!m) return val;
  const ref = vars[m[1]];
  if (!ref) return val;
  return resolveVar(ref.trim(), vars, depth + 1);
}

// ── Colour parsing ────────────────────────────────────────────────────────────
function hexToRgb(hex) {
  const h = hex.replace("#", "");
  if (h.length === 3) {
    return [
      parseInt(h[0] + h[0], 16),
      parseInt(h[1] + h[1], 16),
      parseInt(h[2] + h[2], 16),
    ];
  }
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ];
}

function parseRgba(str) {
  // rgba(r, g, b, a) or rgb(r, g, b)
  const m = str.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
  return null;
}

function parseColor(raw, vars) {
  if (!raw) return null;
  const val = resolveVar(raw, vars);
  if (val.startsWith("#")) return hexToRgb(val);
  if (val.startsWith("rgb")) return parseRgba(val);
  // Named colours
  const named = { white: [255,255,255], black: [0,0,0], transparent: [255,255,255] };
  if (named[val]) return named[val];
  return null;
}

// ── WCAG luminance & contrast ─────────────────────────────────────────────────
function linearize(c) {
  const s = c / 255;
  return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

function luminance([r, g, b]) {
  return 0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b);
}

function contrastRatio(c1, c2) {
  const L1 = luminance(c1);
  const L2 = luminance(c2);
  const lighter = Math.max(L1, L2);
  const darker  = Math.min(L1, L2);
  return (lighter + 0.05) / (darker + 0.05);
}

// ── Colour pairs to check ─────────────────────────────────────────────────────
// Format: [label, foreground-token, background-token]
const pairs = [
  // Core text on backgrounds
  ["foreground on background",          "--foreground",        "--background"],
  ["muted-foreground on background",    "--muted-foreground",  "--background"],
  ["muted-foreground on card",          "--muted-foreground",  "--card"],
  ["muted-foreground on muted",         "--muted-foreground",  "--muted"],
  // Interactive elements
  ["primary-foreground on primary",     "--primary-foreground","--primary"],
  ["white on destructive",              "#ffffff",             "--destructive"],
  ["white on success",                  "#ffffff",             "--success"],
  ["white on warning",                  "#ffffff",             "--warning"],
  // Brand gradient midpoint ≈ brand-500 (#6366f1)
  ["white on brand-500",                "#ffffff",             "--brand-500"],
  // Input label
  ["foreground on input-background",    "--foreground",        "--input-background"],
];

// ── Run checks ────────────────────────────────────────────────────────────────
function checkTheme(theme, label) {
  console.log(`\n${"═".repeat(80)}`);
  console.log(`  ${label}`);
  console.log("═".repeat(80));
  console.log(
    `${"Pair".padEnd(42)} ${"Ratio".padStart(6)}  ${"AA (4.5)".padEnd(10)} ${"AA-Large (3)".padEnd(14)} Status`
  );
  console.log("─".repeat(80));

  const failures = [];

  for (const [name, fgRaw, bgRaw] of pairs) {
    const fgToken = fgRaw.startsWith("--") ? theme[fgRaw] ?? fgRaw : fgRaw;
    const bgToken = bgRaw.startsWith("--") ? theme[bgRaw] ?? bgRaw : bgRaw;
    const fg = parseColor(fgRaw.startsWith("#") ? fgRaw : fgToken, theme);
    const bg = parseColor(bgRaw.startsWith("#") ? bgRaw : bgToken, theme);

    if (!fg || !bg) {
      console.log(`${name.padEnd(42)} ${"SKIP".padStart(6)}  (could not parse colour)`);
      continue;
    }

    const ratio = contrastRatio(fg, bg);
    const passAA      = ratio >= 4.5;
    const passAALarge = ratio >= 3.0;
    const overall     = passAA ? "✅ PASS" : passAALarge ? "⚠  LARGE" : "❌ FAIL";

    if (!passAA) failures.push({ name, ratio, passAALarge });

    console.log(
      `${name.padEnd(42)} ${ratio.toFixed(2).padStart(6)}  ${(passAA ? "PASS" : "FAIL").padEnd(10)} ${(passAALarge ? "PASS" : "FAIL").padEnd(14)} ${overall}`
    );
  }

  if (failures.length === 0) {
    console.log("\n  ✅ All pairs pass WCAG AA (4.5:1).");
  } else {
    console.log(`\n  ⚠  ${failures.length} pair(s) below 4.5:1:`);
    for (const f of failures) {
      const verdict = f.passAALarge ? "passes AA-Large (≥3:1) only" : "fails AA-Large too";
      console.log(`     • ${f.name}: ${f.ratio.toFixed(2)} — ${verdict}`);
    }
  }
}

checkTheme(lightTheme, "LIGHT THEME");
checkTheme(darkTheme,  "DARK THEME");

console.log("\n" + "═".repeat(80));
console.log("  Notes");
console.log("═".repeat(80));
console.log("  • Ratios computed with WCAG 2.1 relative luminance formula.");
console.log("  • Warning colours (amber/warning) on white are intentionally borderline;");
console.log("    pair them with bold weight (AA-Large passes at 3:1) or add an icon.");
console.log("  • rgba() backgrounds are flattened to their base colour (alpha ignored).");
console.log("  • NOT run in a browser — visual rendering not verified.");
