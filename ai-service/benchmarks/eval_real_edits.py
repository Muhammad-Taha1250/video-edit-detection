#!/usr/bin/env python3
"""
Evaluation Harness for Real-World Edited Videos.
================================================

Evaluates Video Edit Detection models (final_v3 or final_real) against real human
and natural edits with ground truth labels.

Usage:
    python ai-service/benchmarks/eval_real_edits.py \\
        --edited ~/fyp_data/real_edits_test \\
        --clean ~/fyp_data/test_source_material \\
        --labels ~/fyp_data/labels/real_edits_ground_truth.csv \\
        --model-set v3 \\
        --tol 0.2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── Early Argument Parsing for MODEL_SET ─────────────────────────────
# MODEL_SET must be set before analyze_video is imported.
_temp_parser = argparse.ArgumentParser(add_help=False)
_temp_parser.add_argument("--model-set", choices=["v3", "real", "final_v3", "final_real"], default="v3")
_temp_args, _ = _temp_parser.parse_known_args()

_selected_model_set = "final_v3" if _temp_args.model_set in ("v3", "final_v3") else "final_real"
os.environ["MODEL_SET"] = _selected_model_set

# Add ai-service to sys.path and import inference pipeline
_HERE = Path(__file__).resolve().parent
AI_SERVICE = _HERE.parent
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))

from service.inference import analyze_video, get_active_model_info

REPO_ROOT = AI_SERVICE.parent
DOCS_DIR = REPO_ROOT / "docs"

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Video Edit Detection on real-world edited videos."
    )
    parser.add_argument(
        "--edited",
        type=Path,
        default=Path("~/fyp_data/real_edits_test").expanduser(),
        help="Folder containing real edited test videos (default: ~/fyp_data/real_edits_test)",
    )
    parser.add_argument(
        "--clean",
        type=Path,
        default=Path("~/fyp_data/test_source_material").expanduser(),
        help="Folder containing clean source videos (default: ~/fyp_data/test_source_material)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("~/fyp_data/labels/real_edits_ground_truth.csv").expanduser(),
        help="CSV file containing ground truth labels (default: ~/fyp_data/labels/real_edits_ground_truth.csv)",
    )
    parser.add_argument(
        "--model-set",
        choices=["v3", "real", "final_v3", "final_real"],
        default="v3",
        help="Model set to evaluate: 'v3' (synthetic models) or 'real' (real clips models) (default: v3)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.2,
        help="Primary time tolerance in seconds for locating deletion cut (default: 0.2)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Custom output CSV path (default: real_eval_<model-set>.csv in repo root)",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Custom output Markdown report path (default: docs/REAL_EVAL_<model-set>.md)",
    )
    return parser.parse_args()


def load_ground_truth(labels_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads labels CSV and partitions into valid high-confidence rows and excluded rows.
    Rules:
      - Use only rows with confidence high (case-insensitive)
      - List clip2_* separately as 'source not found, excluded'
    """
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_path}")

    df = pd.read_csv(labels_path)
    df.columns = [c.strip().lower() for c in df.columns]

    is_high_conf = df["confidence"].astype(str).str.strip().str.lower() == "high"
    is_clip2 = df["filename"].astype(str).str.startswith("clip2_")

    excluded_mask = (~is_high_conf) | is_clip2
    valid_df = df[~excluded_mask].copy()
    excluded_df = df[excluded_mask].copy()

    return valid_df, excluded_df


def extract_family(name: str) -> str:
    """Extracts family identifier like 'clip1' from 'clip1_deletion.mp4'."""
    stem = Path(name).stem
    parts = stem.split("_")
    return parts[0] if parts else stem


def run_video_analysis(video_path: Path, job_prefix: str) -> tuple[dict[str, Any] | None, float, str | None]:
    """Runs analyze_video, catching errors and measuring elapsed seconds."""
    t0 = time.perf_counter()
    try:
        res = analyze_video(video_path, job_id=f"{job_prefix}_{video_path.stem}")
        elapsed = time.perf_counter() - t0
        return res, elapsed, None
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return None, elapsed, str(exc)


def evaluate_deletion_events(
    events: list[dict],
    expected_cut_s: float,
    tol: float,
) -> tuple[bool, bool, float | None, list[dict], list[dict]]:
    """
    Evaluates events for a deletion video against expected cut time at given tolerance:
      (a) located: any detected event within +/- tol of expected_cut_s (any type)
      (b) type-correct: located AND event type is 'deletion'
      (c) extra events: events elsewhere in the same video
    Returns: (is_located, is_type_correct, timing_error, matching_events, extra_events)
    """
    matching = []
    extra = []

    for ev in events:
        t_ev = float(ev.get("start_time", ev.get("start_time_s", 0.0)))
        err = abs(t_ev - expected_cut_s)
        if err <= tol:
            matching.append((err, ev))
        else:
            extra.append(ev)

    if not matching:
        return False, False, None, [], extra

    # Sort matching by smallest timing error
    matching.sort(key=lambda x: x[0])
    best_err, best_ev = matching[0]

    # Any additional events within tolerance beyond the first are treated as extra
    for _, rem_ev in matching[1:]:
        extra.append(rem_ev)

    is_located = True
    ev_type = str(best_ev.get("edit_type", best_ev.get("type", ""))).lower()
    is_type_correct = (ev_type == "deletion")

    return is_located, is_type_correct, best_err, [best_ev], extra


def main() -> None:
    args = parse_args()
    model_set_arg = "v3" if args.model_set in ("v3", "final_v3") else "real"
    model_info = get_active_model_info()

    print("=" * 90)
    print("  REAL-WORLD VIDEO EDIT DETECTION EVALUATION HARNESS")
    print("=" * 90)
    print(f"Active Model Set : {model_info['model_set']} ({model_info['model_name']})")
    print(f"Model Version    : {model_info['model_version']}")
    print(f"Training Data    : {model_info['training_data_description']}")
    print(f"Edited Videos    : {args.edited}")
    print(f"Clean Videos     : {args.clean}")
    print(f"Ground Truth CSV : {args.labels}")
    print(f"Primary Tol      : ±{args.tol:.2f} s (also evaluating ±0.10 s and ±0.50 s)")
    print("=" * 90)

    # 1. Load Ground Truth Labels
    valid_gt_df, excluded_gt_df = load_ground_truth(args.labels)
    print(f"\nLoaded {len(valid_gt_df)} valid test video records (confidence == 'high').")
    print(f"Excluded {len(excluded_gt_df)} video records (source not found / low confidence):")
    for _, ex_row in excluded_gt_df.iterrows():
        print(f"  - {ex_row['filename']}: {ex_row.get('notes', 'source not found, excluded')}")

    # Map filename -> ground truth row
    gt_map: dict[str, dict] = {}
    for _, row in valid_gt_df.iterrows():
        gt_map[row["filename"]] = row.to_dict()

    # Discover clean videos
    if not args.clean.exists():
        sys.exit(f"\n❌ ERROR: Clean videos folder does not exist: {args.clean}")
    clean_video_paths = sorted(
        p for p in args.clean.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")
    )
    print(f"Discovered {len(clean_video_paths)} clean source videos in {args.clean}.")

    # Gather test queue
    # Categories: 'deletion', 'dimmed', 'reversed', 'clean'
    video_queue: list[dict[str, Any]] = []

    # Add valid edited videos
    for fname, gt in gt_map.items():
        vpath = args.edited / fname
        if not vpath.exists():
            print(f"  ⚠ Warning: Test file listed in ground truth not found on disk: {vpath}")
            continue
        video_queue.append({
            "path": vpath,
            "filename": fname,
            "category": gt["edit_type"],
            "source_file": gt["source_file"],
            "family": extract_family(fname),
            "expected_start_s": float(gt["edit_start_s"]) if gt["edit_type"] == "deletion" else None,
            "expected_end_s": float(gt["edit_end_s"]) if gt["edit_type"] == "deletion" else None,
            "gt_notes": gt.get("notes", ""),
        })

    # Add clean source videos
    for cpath in clean_video_paths:
        video_queue.append({
            "path": cpath,
            "filename": cpath.name,
            "category": "clean",
            "source_file": cpath.name,
            "family": cpath.stem,
            "expected_start_s": None,
            "expected_end_s": None,
            "gt_notes": "clean source video (no edits)",
        })

    print(f"\nTotal videos to evaluate: {len(video_queue)} (10 deletions, 10 dimmed, 10 reversed, {len(clean_video_paths)} clean)")
    print("-" * 90)

    # 2. Run Video Analysis on All Videos
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for idx, item in enumerate(video_queue, start=1):
        vpath = item["path"]
        vname = item["filename"]
        cat = item["category"]

        print(f"[{idx:2d}/{len(video_queue)}] Analyzing {vname:<24} ({cat:<8}) … ", end="", flush=True)

        res, proc_s, err = run_video_analysis(vpath, job_prefix=f"eval_{model_set_arg}")

        if err is not None:
            print(f"❌ ERROR: {err} ({proc_s:.2f} s)")
            errors.append({"video": vname, "category": cat, "error": err, "proc_s": proc_s})
            records.append({
                "video_name": vname,
                "filename": vname,
                "category": cat,
                "family": item["family"],
                "source_file": item["source_file"],
                "duration_s": 0.0,
                "gt_type": cat,
                "gt_start_s": item["expected_start_s"],
                "proc_s": proc_s,
                "events": [],
                "error": err,
                "status": "ERROR",
            })
            continue

        events = res.get("events", []) if res else []
        dur_s = float(res.get("duration", 0.0)) if res else 0.0
        n_ev = len(events)
        ev_summary = f"{n_ev} event(s)" if n_ev > 0 else "0 events"
        print(f"✓ {dur_s:4.2f} s clip in {proc_s:5.2f} s → {ev_summary}")

        records.append({
            "video_name": vname,
            "filename": vname,
            "category": cat,
            "family": item["family"],
            "source_file": item["source_file"],
            "duration_s": dur_s,
            "gt_type": cat,
            "gt_start_s": item["expected_start_s"],
            "proc_s": proc_s,
            "events": events,
            "error": None,
            "status": "SUCCESS",
        })

    # 3. Multi-Tolerance Deletion Analysis
    eval_tolerances = [0.1, 0.2, 0.5]
    if args.tol not in eval_tolerances:
        eval_tolerances.append(args.tol)
        eval_tolerances.sort()

    del_records = [r for r in records if r["category"] == "deletion" and r["status"] == "SUCCESS"]
    n_deletions = len(del_records)

    tol_results: dict[float, dict[str, Any]] = {}
    for tol in eval_tolerances:
        located_count = 0
        type_correct_count = 0
        timing_errors = []
        extra_events_total = 0

        for r in del_records:
            is_loc, is_typ, err_s, matched, extra = evaluate_deletion_events(
                r["events"], r["gt_start_s"], tol
            )
            if is_loc:
                located_count += 1
                if err_s is not None:
                    timing_errors.append(err_s)
            if is_typ:
                type_correct_count += 1
            extra_events_total += len(extra)

        tol_results[tol] = {
            "tol": tol,
            "total_deletions": n_deletions,
            "located_count": located_count,
            "located_rate": (located_count / n_deletions) if n_deletions else 0.0,
            "type_correct_count": type_correct_count,
            "type_correct_rate": (type_correct_count / n_deletions) if n_deletions else 0.0,
            "timing_errors": timing_errors,
            "mean_timing_err": float(np.mean(timing_errors)) if timing_errors else None,
            "median_timing_err": float(np.median(timing_errors)) if timing_errors else None,
            "min_timing_err": float(np.min(timing_errors)) if timing_errors else None,
            "max_timing_err": float(np.max(timing_errors)) if timing_errors else None,
            "extra_events_total": extra_events_total,
        }

    # Evaluate per-video primary tolerance annotations
    for r in records:
        if r["category"] == "deletion" and r["status"] == "SUCCESS":
            is_loc, is_typ, err_s, matched, extra = evaluate_deletion_events(
                r["events"], r["gt_start_s"], args.tol
            )
            r["is_located"] = is_loc
            r["is_type_correct"] = is_typ
            r["timing_error_s"] = round(err_s, 4) if err_s is not None else None
            r["extra_events_count"] = len(extra)
        else:
            r["is_located"] = False
            r["is_type_correct"] = False
            r["timing_error_s"] = None
            r["extra_events_count"] = len(r["events"])

    # 4. False Alarm Analysis by Category
    cat_stats: dict[str, dict[str, Any]] = {}
    for cat in ["clean", "dimmed", "reversed", "deletion_extra"]:
        if cat == "deletion_extra":
            sub = del_records
            total_vids = len(sub)
            vids_with_fa = sum(1 for r in sub if r["extra_events_count"] > 0)
            total_events = sum(r["extra_events_count"] for r in sub)
        else:
            sub = [r for r in records if r["category"] == cat and r["status"] == "SUCCESS"]
            total_vids = len(sub)
            vids_with_fa = sum(1 for r in sub if len(r["events"]) > 0)
            total_events = sum(len(r["events"]) for r in sub)

        fa_rate_per_vid = (total_events / total_vids) if total_vids else 0.0
        pct_clean = ((total_vids - vids_with_fa) / total_vids * 100.0) if total_vids else 0.0
        cat_stats[cat] = {
            "total_videos": total_vids,
            "videos_with_fa": vids_with_fa,
            "clean_videos": total_vids - vids_with_fa,
            "clean_pct": pct_clean,
            "total_events": total_events,
            "events_per_vid": fa_rate_per_vid,
        }

    # 5. Per-Family Breakdown
    # Map families (clip1, clip3, ... clip11) to family record
    family_order = [f"clip{i}" for i in range(1, 12) if i != 2]
    family_table_rows = []
    for fam in family_order:
        fam_del = next((r for r in records if r["family"] == fam and r["category"] == "deletion"), None)
        fam_dim = next((r for r in records if r["family"] == fam and r["category"] == "dimmed"), None)
        fam_rev = next((r for r in records if r["family"] == fam and r["category"] == "reversed"), None)
        # Find corresponding clean source file
        src_file = fam_del["source_file"] if fam_del else (fam_dim["source_file"] if fam_dim else "")
        fam_cln = next((r for r in records if (r.get("filename") == src_file or r.get("source_file") == src_file) and r["category"] == "clean"), None)

        del_loc_str = "YES" if fam_del and fam_del["is_located"] else "NO"
        del_typ_str = "YES" if fam_del and fam_del["is_type_correct"] else "NO"
        timing_err_str = f"{fam_del['timing_error_s']:.3f} s" if fam_del and fam_del["timing_error_s"] is not None else "-"
        dim_ev_count = len(fam_dim["events"]) if fam_dim else 0
        rev_ev_count = len(fam_rev["events"]) if fam_rev else 0
        cln_ev_count = len(fam_cln["events"]) if fam_cln else 0
        tot_proc_s = sum(
            r["proc_s"] for r in [fam_del, fam_dim, fam_rev] if r is not None
        )

        family_table_rows.append({
            "family": fam,
            "source_file": src_file,
            "del_loc": del_loc_str,
            "del_type": del_typ_str,
            "timing_err": timing_err_str,
            "dim_ev": dim_ev_count,
            "rev_ev": rev_ev_count,
            "cln_ev": cln_ev_count,
            "tot_proc_s": tot_proc_s,
        })

    # ── Console Output Tables ─────────────────────────────────────────

    # Table 1: Multi-Tolerance Performance
    print("\n" + "=" * 90)
    print(f"TABLE 1: DELETION DETECTION PERFORMANCE ({model_info['model_set']})")
    print("=" * 90)
    print(f"{'Tolerance':<12} | {'Located':<14} | {'Type-Correct':<16} | {'Mean Timing Error':<18} | {'Median Error'}")
    print("-" * 90)
    for tol, tr in tol_results.items():
        loc_str = f"{tr['located_count']}/{tr['total_deletions']} ({tr['located_rate']*100:.1f}%)"
        typ_str = f"{tr['type_correct_count']}/{tr['total_deletions']} ({tr['type_correct_rate']*100:.1f}%)"
        mean_err_str = f"{tr['mean_timing_err']:.3f} s" if tr['mean_timing_err'] is not None else "-"
        med_err_str = f"{tr['median_timing_err']:.3f} s" if tr['median_timing_err'] is not None else "-"
        is_prim = " (primary)" if tol == args.tol else ""
        print(f"±{tol:.2f} s{is_prim:<4} | {loc_str:<14} | {typ_str:<16} | {mean_err_str:<18} | {med_err_str}")
    print("=" * 90)

    # Table 2: False Alarm Analysis
    print("\n" + "=" * 90)
    print(f"TABLE 2: FALSE ALARM SUMMARY ACROSS CATEGORIES ({model_info['model_set']})")
    print("=" * 90)
    print(f"{'Category':<18} | {'Videos':<8} | {'0 False Alarms':<16} | {'Videos w/ FA':<14} | {'Total Events':<14} | {'Events/Video'}")
    print("-" * 90)
    cat_display_names = {
        "clean": "Clean Sources",
        "dimmed": "Dimmed Clips",
        "reversed": "Reversed Clips",
        "deletion_extra": "Deletion Extra",
    }
    for cat_key in ["clean", "dimmed", "reversed", "deletion_extra"]:
        cs = cat_stats[cat_key]
        clean_str = f"{cs['clean_videos']}/{cs['total_videos']} ({cs['clean_pct']:.1f}%)"
        vids_fa_str = f"{cs['videos_with_fa']}/{cs['total_videos']}"
        print(f"{cat_display_names[cat_key]:<18} | {cs['total_videos']:<8} | {clean_str:<16} | {vids_fa_str:<14} | {cs['total_events']:<14} | {cs['events_per_vid']:.2f}")
    print("=" * 90)

    # Table 3: Per-Family Breakdown
    print("\n" + "=" * 95)
    print(f"TABLE 3: PER-FAMILY EVALUATION SUMMARY (tol = ±{args.tol:.2f} s)")
    print("=" * 95)
    print(f"{'Family':<8} | {'Source Clip':<12} | {'Del Located?':<12} | {'Type Correct?':<14} | {'Timing Err':<12} | {'Dimmed FA':<10} | {'Reversed FA':<12} | {'Clean FA'}")
    print("-" * 95)
    for r in family_table_rows:
        print(f"{r['family']:<8} | {r['source_file']:<12} | {r['del_loc']:<12} | {r['del_type']:<14} | {r['timing_err']:<12} | {r['dim_ev']:<10} | {r['rev_ev']:<12} | {r['cln_ev']}")
    print("=" * 95)

    # Table 4: Excluded Clips
    print("\n" + "=" * 90)
    print("TABLE 4: EXCLUDED CLIPS (Confidence Low / Missing Clean Source)")
    print("=" * 90)
    for _, ex in excluded_gt_df.iterrows():
        print(f"  • {ex['filename']:<24} : {ex.get('notes', 'source not found, excluded')}")
    print("=" * 90)

    # ── Write CSV Output ──────────────────────────────────────────────
    out_csv = args.output_csv or (REPO_ROOT / f"real_eval_{model_set_arg}.csv")
    csv_rows = []
    for r in records:
        events_json = json.dumps([
            {
                "time_s": ev.get("start_time", ev.get("start_time_s")),
                "type": ev.get("edit_type", ev.get("type")),
                "confidence": ev.get("confidence"),
                "evidence_z": ev.get("evidence_z"),
            }
            for ev in r["events"]
        ])
        csv_rows.append({
            "video_name": r["video_name"],
            "category": r["category"],
            "family": r["family"],
            "source_file": r["source_file"],
            "duration_s": round(r["duration_s"], 3),
            "ground_truth_edit_type": r["gt_type"],
            "ground_truth_start_s": r["gt_start_s"],
            "detected_event_count": len(r["events"]),
            "detected_events": events_json,
            "is_located": r["is_located"],
            "is_type_correct": r["is_type_correct"],
            "timing_error_s": r["timing_error_s"],
            "extra_events_count": r["extra_events_count"],
            "processing_time_s": round(r["proc_s"], 3),
            "status": r["status"],
            "error_message": r["error"] or "",
        })

    pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved evaluation CSV → {out_csv}")

    # ── Write Markdown Report ─────────────────────────────────────────
    out_md = args.output_md or (DOCS_DIR / f"REAL_EVAL_{model_set_arg}.md")
    write_markdown_report(
        out_md=out_md,
        model_info=model_info,
        model_set_arg=model_set_arg,
        primary_tol=args.tol,
        tol_results=tol_results,
        cat_stats=cat_stats,
        family_table_rows=family_table_rows,
        excluded_gt_df=excluded_gt_df,
        records=records,
    )
    print(f"✓ Saved evaluation Markdown report → {out_md}\n")


def write_markdown_report(
    out_md: Path,
    model_info: dict[str, Any],
    model_set_arg: str,
    primary_tol: float,
    tol_results: dict[float, dict[str, Any]],
    cat_stats: dict[str, dict[str, Any]],
    family_table_rows: list[dict[str, Any]],
    excluded_gt_df: pd.DataFrame,
    records: list[dict[str, Any]],
) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)

    date_str = time.strftime("%Y-%m-%d")

    # Read active model card if exists
    active_model_dir = model_info.get("model_dir", Path())
    model_card_json_path = active_model_dir / "model_card.json"
    card_data: dict[str, Any] = {}
    if model_card_json_path.exists():
        try:
            card_data = json.loads(model_card_json_path.read_text())
        except Exception:
            pass

    sources_used_str = (
        ", ".join(str(s) for s in card_data.get("sources_used", []))
        if card_data.get("sources_used")
        else f"{card_data.get('num_real_source_clips', 'N/A')} sources"
    )

    # Format Table 1
    t1_lines = [
        "| Time Tolerance | Located (Any Type) | Type-Correct (Deletion) | Mean Timing Error | Median Timing Error | Extra Events |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tol, tr in tol_results.items():
        loc_str = f"**{tr['located_count']} / {tr['total_deletions']}** ({tr['located_rate']*100:.1f}%)"
        typ_str = f"**{tr['type_correct_count']} / {tr['total_deletions']}** ({tr['type_correct_rate']*100:.1f}%)"
        mean_s = f"{tr['mean_timing_err']:.3f} s" if tr['mean_timing_err'] is not None else "-"
        med_s = f"{tr['median_timing_err']:.3f} s" if tr['median_timing_err'] is not None else "-"
        tag = " *(Primary)*" if tol == primary_tol else ""
        t1_lines.append(f"| ±{tol:.2f} s{tag} | {loc_str} | {typ_str} | {mean_s} | {med_s} | {tr['extra_events_total']} |")
    t1_md = "\n".join(t1_lines)

    # Format Table 2
    t2_lines = [
        "| Category | Video Count | Zero False Alarms (%) | Videos with False Alarms | Total Detected Events | Events per Video |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    cat_names = {
        "clean": "Clean Source Material",
        "dimmed": "Dimmed Clips (Whole-Clip)",
        "reversed": "Reversed Clips (Whole-Clip)",
        "deletion_extra": "Deletion Clips (Extra Events)",
    }
    for cat_key in ["clean", "dimmed", "reversed", "deletion_extra"]:
        cs = cat_stats[cat_key]
        clean_str = f"**{cs['clean_videos']} / {cs['total_videos']}** ({cs['clean_pct']:.1f}%)"
        vids_fa_str = f"{cs['videos_with_fa']} / {cs['total_videos']}"
        t2_lines.append(f"| {cat_names[cat_key]} | {cs['total_videos']} | {clean_str} | {vids_fa_str} | {cs['total_events']} | {cs['events_per_vid']:.2f} |")
    t2_md = "\n".join(t2_lines)

    # Format Table 3
    t3_lines = [
        "| Family | Clean Source | Deletion Located? | Deletion Type-Correct? | Timing Error | Dimmed Events | Reversed Events | Clean Source Events | Total Proc Time |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in family_table_rows:
        t3_lines.append(
            f"| `{r['family']}` | `{r['source_file']}` | {r['del_loc']} | {r['del_type']} | "
            f"{r['timing_err']} | {r['dim_ev']} | {r['rev_ev']} | {r['cln_ev']} | {r['tot_proc_s']:.2f} s |"
        )
    t3_md = "\n".join(t3_lines)

    # Format Table 4: Excluded clips
    t4_lines = [
        "| Excluded File | Stated Reason | Exclusion Justification |",
        "| :--- | :--- | :--- |",
    ]
    for _, ex in excluded_gt_df.iterrows():
        t4_lines.append(f"| `{ex['filename']}` | {ex.get('notes', 'source not found')} | Confidence marked low; source not found in dataset |")
    t4_md = "\n".join(t4_lines)

    # Format Per-Video Table
    pv_lines = [
        "| Video | Category | Duration | Status | Events Detected | Primary Tol Located? | Timing Error | Processing Time |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        loc_str = "YES" if r["is_located"] else ("NO" if r["category"] == "deletion" else "-")
        err_str = f"{r['timing_error_s']:.3f} s" if r["timing_error_s"] is not None else "-"
        ev_summary = f"{len(r['events'])} event(s)" if r["events"] else "0"
        pv_lines.append(
            f"| `{r['video_name']}` | {r['category']} | {r['duration_s']:.2f} s | {r['status']} | "
            f"{ev_summary} | {loc_str} | {err_str} | {r['proc_s']:.2f} s |"
        )
    pv_md = "\n".join(pv_lines)

    content = f"""# Real-World Video Edit Detection Benchmark Evaluation

**Evaluation Date**: {date_str}  
**Evaluated Model Set**: `{model_info['model_set']}` (`{model_set_arg}`)  
**Primary Tolerance**: ±{primary_tol:.2f} s  

---

## 1. Active Model Card

- **Model Name**: {card_data.get('model_name', model_info['model_name'])}
- **Model Version**: {card_data.get('version', model_info['model_version'])}
- **Model Directory**: `{model_info['model_dir']}`
- **Training Data Description**: {card_data.get('training_data_description', model_info['training_data_description'])}
- **Sources Used**: {sources_used_str}
- **Operating Thresholds**: `cut_threshold = {card_data.get('operating_thresholds', {}).get('thresh_cut', 'N/A')}`, `framedrop_threshold = {card_data.get('operating_thresholds', {}).get('thresh_fd', 'N/A')}`

---

## 2. Deletion Detection & Localization Performance

For deletion edits, ground truth specifies an abrupt cut discontinuity at `edit_start_s`. An edit is:
- **Located**: At least one event detected within $\\pm \\text{tol}$ of `edit_start_s` (any classified type).
- **Type-Correct**: Located AND classified strictly as a `deletion`.

{t1_md}

---

## 3. False Alarm Analysis Across Non-Discontinuous Transformations

Invariance testing checks whole-clip transformations without spatial-temporal cut jumps (`dimmed`, `reversed`, and untouched `clean` sources). Any detected cut or frame-drop event in these videos is counted as a false alarm:

{t2_md}

---

## 4. Per-Family Detailed Results

Comparison of all 10 evaluated families (`clip1`, `clip3`..`clip11`) alongside their clean origin video:

{t3_md}

---

## 5. Excluded Test Videos

The following videos were excluded according to benchmark rules:

{t4_md}

---

## 6. Comprehensive Per-Video Execution Details

{pv_md}

---

## 7. Limitations

> **Benchmark Limitations**:
> 1. **Clip Lengths**: Test clips are 1.2–4.4 s long, representing very short mobile video snippets.
> 2. **Deletion Durations**: Deletion segments are 0.33–0.67 s long.
> 3. **Edit Scope**: Only deletion cuts are evaluated on real human edits (insertion and duplication were not provided with human ground truth).
> 4. **Sample Size**: Evaluated 10 deletion clips, 10 dimmed clips, 10 reversed clips, and 10 clean source clips ($n = 40$ videos evaluated; 3 videos in the `clip2` family excluded due to missing source material).
"""
    out_md.write_text(content)


if __name__ == "__main__":
    main()
