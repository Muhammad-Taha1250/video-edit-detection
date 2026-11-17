#!/usr/bin/env python3
"""
ai-service/benchmarks/eval_v4.py

Evaluation Harness for V4 Real-World Edited Videos.
Evaluates Video Edit Detection models (final_v3 or final_real) against real-world edits.

Usage:
    python ai-service/benchmarks/eval_v4.py \\
        --videos ~/fyp_data/v4_real_edits/videos \\
        --labels ~/fyp_data/v4_real_edits/labels_clean.csv \\
        --model-set v3|real \\
        --tol 0.3

Notes:
    - MODEL_SET is mapped to 'final_v3' or 'final_real' and exported to os.environ
      BEFORE importing analyze_video.
    - Appends every run (timestamp, model_set, tol) to docs/v4_runs.log.
      Prints a warning if the same model_set has already been run.
    - Evaluates junction localization and type-correctness across tol in (0.15, 0.3, 0.6) s.
    - Computes exact Clopper-Pearson 95% confidence intervals per independent scene.
    - Simulates chance baseline (1000 random event draws per video).
    - Evaluates false alarm rates on negative video groups (lighting, blur, whole reversal).
    - Evaluates cadence_v2 negatives across all V4 videos.
    - Generates v4_eval_<model-set>.csv and docs/V4_EVAL_<model-set>.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

# ── Early Argument Parsing for MODEL_SET ─────────────────────────────────────
# MODEL_SET must be set before analyze_video is imported.
_temp_parser = argparse.ArgumentParser(add_help=False)
_temp_parser.add_argument(
    "--model-set",
    choices=["v3", "real", "final_v3", "final_real"],
    default="v3",
)
_temp_args, _ = _temp_parser.parse_known_args()

_selected_model_set = "final_v3" if _temp_args.model_set in ("v3", "final_v3") else "final_real"
os.environ["MODEL_SET"] = _selected_model_set

# Add ai-service to sys.path and import inference pipeline
_HERE = Path(__file__).resolve().parent
AI_SERVICE = _HERE.parent
REPO_ROOT = AI_SERVICE.parent
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))

from service.inference import analyze_video, get_active_model_info
from pipeline.cadence_v2 import cadence_report

DOCS_DIR = REPO_ROOT / "docs"
RUNS_LOG_PATH = DOCS_DIR / "v4_runs.log"

TOLS = [0.15, 0.30, 0.60]


# ─────────────────────────────────────────────────────────────────────────────
# Helper & Statistical Functions
# ─────────────────────────────────────────────────────────────────────────────

def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Computes exact Clopper-Pearson 95% confidence interval for k successes in n trials.
    Uses scipy.stats.beta or math bisection fallback.
    """
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        return (0.0, 1.0)

    try:
        import scipy.stats
        lower = 0.0 if k == 0 else float(scipy.stats.beta.ppf(alpha / 2.0, k, n - k + 1))
        upper = 1.0 if k == n else float(scipy.stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        return (round(lower, 4), round(upper, 4))
    except ImportError:
        def p_ge_k(p: float, k_val: int) -> float:
            s = 0.0
            for j in range(k_val, n + 1):
                s += math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j))
            return s

        if k == 0:
            lower = 0.0
        else:
            lo, hi = 0.0, 1.0
            target = alpha / 2.0
            for _ in range(60):
                mid = (lo + hi) / 2.0
                if p_ge_k(mid, k) < target:
                    hi = mid
                else:
                    lo = mid
            lower = lo

        if k == n:
            upper = 1.0
        else:
            lo, hi = 0.0, 1.0
            target = alpha / 2.0
            for _ in range(60):
                mid = (lo + hi) / 2.0
                p_val = 1.0 - p_ge_k(mid, k + 1)
                if p_val < target:
                    lo = mid
                else:
                    hi = mid
            upper = hi

        return (round(lower, 4), round(upper, 4))


def parse_scene_id(filename: str) -> int:
    """Extracts numeric scene identifier from clip name e.g. 'deletion_clip_17.mov' -> 17."""
    name = Path(filename).stem.lower()
    m = re.search(r"clip[_\s]*(\d+)", name)
    if m:
        return int(m.group(1))
    digits = re.findall(r"\d+", name)
    return int(digits[0]) if digits else 0


def simulate_chance_baseline(
    duration: float,
    junction_times: List[float],
    n_detected_events: int,
    tol: float,
    n_draws: int = 1000,
    seed: int = 42,
) -> float:
    """
    Simulates chance baseline by placing n_detected_events randomly across duration
    over n_draws Monte Carlo iterations.
    Returns average fraction of junctions located by chance.
    """
    if duration <= 0 or not junction_times or n_detected_events <= 0:
        return 0.0

    rng = np.random.default_rng(seed)
    # Generate random event times in [0, duration]
    rand_events = rng.uniform(0.0, duration, size=(n_draws, n_detected_events))
    juncs = np.array(junction_times)  # shape (N_j,)

    # diffs shape: (n_draws, n_events, n_juncs)
    diffs = np.abs(rand_events[:, :, None] - juncs[None, None, :])
    # For each draw and each junction, find min diff to any random event
    min_diffs = np.min(diffs, axis=1)  # shape (n_draws, n_juncs)
    # Check if junction is located within tol
    located_per_draw = np.mean(min_diffs <= tol, axis=1)  # shape (n_draws,)

    return float(np.mean(located_per_draw))


def update_runs_log(runs_log: Path, model_set: str, tol: float) -> None:
    """Appends current run to docs/v4_runs.log and warns if model_set was already run."""
    runs_log.parent.mkdir(parents=True, exist_ok=True)
    already_run = False
    if runs_log.exists():
        try:
            with open(runs_log, "r", encoding="utf-8") as f:
                content = f.read()
                # Check for prior run with the same model set
                if f"model_set={model_set}" in content:
                    already_run = True
        except Exception:
            pass

    if already_run:
        print("\n" + "!" * 80)
        print(f"⚠️  WARNING: Model set '{model_set}' has already been evaluated previously in {runs_log}!")
        print("!" * 80 + "\n")

    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(runs_log, "a", encoding="utf-8") as f:
        f.write(f"{timestamp_str} | model_set={model_set} | tol={tol:.2f}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Parsing CLI Arguments
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Video Edit Detection models on V4 real-world edited videos."
    )
    parser.add_argument(
        "--videos",
        type=Path,
        default=Path("~/fyp_data/v4_real_edits/videos").expanduser(),
        help="Folder containing V4 video files (default: ~/fyp_data/v4_real_edits/videos)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("~/fyp_data/v4_real_edits/labels_clean.csv").expanduser(),
        help="CSV file containing clean ground truth labels (default: ~/fyp_data/v4_real_edits/labels_clean.csv)",
    )
    parser.add_argument(
        "--model-set",
        choices=["v3", "real", "final_v3", "final_real"],
        default="v3",
        help="Model set: 'v3' (synthetic final_v3) or 'real' (real clips final_real)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.3,
        help="Primary time tolerance in seconds for junction localization (default: 0.3)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Custom output CSV path (default: v4_eval_<model-set>.csv)",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Custom output Markdown report path (default: docs/V4_EVAL_<model-set>.md)",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main Evaluation Workflow
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    model_set_short = "v3" if args.model_set in ("v3", "final_v3") else "real"
    model_set_dir = "final_v3" if model_set_short == "v3" else "final_real"

    videos_dir = args.videos.resolve()
    labels_path = args.labels.resolve()

    if not videos_dir.exists():
        print(f"Error: Videos directory not found: {videos_dir}", file=sys.stderr)
        sys.exit(1)
    if not labels_path.exists():
        print(f"Error: Labels CSV not found: {labels_path}", file=sys.stderr)
        sys.exit(1)

    out_csv = args.output_csv or (REPO_ROOT / f"v4_eval_{model_set_short}.csv")
    out_md = args.output_md or (DOCS_DIR / f"V4_EVAL_{model_set_short}.md")

    # 1. Update runs log
    update_runs_log(RUNS_LOG_PATH, model_set_short, args.tol)

    print("=" * 85)
    print("                      V4 REAL EDITS EVALUATION HARNESS")
    print(f"  Model Set      : {model_set_short} ({model_set_dir})")
    print(f"  Videos Folder  : {videos_dir}")
    print(f"  Labels CSV     : {labels_path}")
    print(f"  Primary Tol    : ±{args.tol:.2f} s (Evaluating across {TOLS})")
    print(f"  Output CSV     : {out_csv}")
    print(f"  Output Report  : {out_md}")
    print("=" * 85)

    # 2. Load and partition labels into CONSISTENT vs DOUBTFUL
    with open(labels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        all_label_rows = list(reader)

    consistent_rows: List[Dict[str, Any]] = []
    doubtful_rows: List[Dict[str, Any]] = []

    for r in all_label_rows:
        verdict = r.get("verdict", "CONSISTENT").strip().upper()
        if verdict == "DOUBTFUL":
            doubtful_rows.append(r)
        else:
            consistent_rows.append(r)

    print(f"\n[*] Loaded {len(all_label_rows)} label entries from {labels_path.name}:")
    print(f"    • CONSISTENT rows for main evaluation: {len(consistent_rows)}")
    print(f"    • DOUBTFUL rows reported separately : {len(doubtful_rows)}")

    # 3. Discover video files on disk (case-insensitive lookup)
    video_file_map: Dict[str, Path] = {}
    for vf in videos_dir.iterdir():
        if vf.is_file() and not vf.name.startswith(".") and vf.suffix.lower() in (".mov", ".mp4"):
            video_file_map[vf.name.lower()] = vf

    print(f"[*] Discovered {len(video_file_map)} video files in {videos_dir.name}/.")

    # 4. Group ground-truth annotations by normalized video filename
    labels_by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in consistent_rows:
        fn_key = Path(r["filename"]).name.lower()
        labels_by_video[fn_key].append(r)

    # All unique videos to analyze (all videos in directory)
    videos_to_analyze = sorted(video_file_map.keys())

    # 5. Run inference on all videos
    print(f"\n[*] Running inference ({model_set_short}) across {len(videos_to_analyze)} videos...")
    analysis_cache: Dict[str, Dict[str, Any]] = {}
    timings_cache: Dict[str, Dict[str, Any]] = {}
    inf_cache_dir = Path("/tmp/v4_inf_cache")
    inf_cache_dir.mkdir(parents=True, exist_ok=True)

    for idx, fn_key in enumerate(videos_to_analyze, 1):
        v_path = video_file_map[fn_key]
        c_file = inf_cache_dir / f"{model_set_short}_{fn_key}.json"

        if c_file.exists():
            try:
                with open(c_file, "r", encoding="utf-8") as cf:
                    cached_data = json.load(cf)
                    res = cached_data["res"]
                    elapsed = float(cached_data["elapsed_s"])
                print(f"    [{idx:02d}/{len(videos_to_analyze):02d}] Loaded cached {v_path.name}...")
            except Exception:
                res = None
        else:
            res = None

        if res is None:
            print(f"    [{idx:02d}/{len(videos_to_analyze):02d}] Analyzing {v_path.name}...")
            t0 = time.perf_counter()
            try:
                res = analyze_video(v_path, job_id=f"v4_{model_set_short}_{v_path.stem}")
                elapsed = time.perf_counter() - t0
                # Cache serialized result
                try:
                    with open(c_file, "w", encoding="utf-8") as cf:
                        json.dump({"res": res, "elapsed_s": elapsed}, cf)
                except Exception:
                    pass
            except Exception as exc:
                print(f"        [!] ERROR analyzing {v_path.name}: {exc}", file=sys.stderr)
                res = {"events": [], "cadence": {"checked": False, "detected": False}, "stage_timings": {}}
                elapsed = time.perf_counter() - t0

        analysis_cache[fn_key] = res
        timings_cache[fn_key] = {
            "elapsed_s": elapsed,
            "stage_timings": res.get("stage_timings", {}),
            "video_path": v_path,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # 6. Evaluation: Junction Localization & Type Correctness
    # ─────────────────────────────────────────────────────────────────────────
    # Families categorized:
    # Edited: 'deletion', 'insertion', 'duplication', 'reversal_segment'
    # Negatives: 'natural_lighting_change', 'blur_whole_clip', 'reversal_whole'
    print("\n[*] Scoring junction localization, typing accuracy, and chance baselines...")

    # Data structures for results
    # per-junction record list for CSV export
    junction_eval_records: List[Dict[str, Any]] = []

    # Per-family stats: family -> tol -> dict of counters
    # Evaluated families:
    EDITED_FAMILIES = ["deletion", "insertion", "duplication", "reversal_segment"]
    family_stats: Dict[str, Dict[float, Dict[str, Any]]] = {
        fam: {
            t: {
                "total_junctions": 0,
                "located_junctions": 0,
                "type_correct_junctions": 0,
                "scene_located": set(),
                "scene_type_correct": set(),
                "all_scenes": set(),
                "extra_events": 0,
                "chance_sum": 0.0,
                "chance_count": 0,
            }
            for t in TOLS
        }
        for fam in EDITED_FAMILIES
    }

    # Confusion counts: ground_truth_type -> detected_type -> count
    confusion_matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # Extra events tracking per video
    video_extra_events: Dict[str, int] = defaultdict(int)

    # Negative groups tracking: group -> list of video results
    negative_groups: Dict[str, List[Dict[str, Any]]] = {
        "natural_lighting_change": [],
        "blur_whole_clip": [],
        "reversal_whole": [],
    }

    # Cadence detections tracking
    cadence_by_family: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"total": 0, "detected": 0, "flagged": []})

    # Process all videos
    for fn_key, v_path in sorted(video_file_map.items()):
        res = analysis_cache[fn_key]
        events = res.get("events", [])
        duration = float(res.get("summary", {}).get("duration_seconds", 0.0))
        if duration <= 0:
            duration = 15.0

        label_entries = labels_by_video.get(fn_key, [])
        scene_id = parse_scene_id(fn_key)

        # Cadence check recording
        cad_info = res.get("cadence", {})
        cad_detected = bool(cad_info.get("detected", False))

        # Determine family of the video
        if label_entries:
            raw_edit_type = label_entries[0].get("edit_type", "unknown").lower()
            if raw_edit_type == "brightness_change":
                fam_key = "natural_lighting_change"
            elif raw_edit_type == "other":
                fam_key = "blur_whole_clip"
            elif raw_edit_type == "reversal_whole":
                fam_key = "reversal_whole"
            else:
                fam_key = raw_edit_type
        else:
            # Fallback family parse from name
            fam_prefix = fn_key.split("_clip")[0] if "_clip" in fn_key else fn_key
            if fam_prefix in ("dimmed", "dim"):
                fam_key = "natural_lighting_change"
            elif fam_prefix in ("blurred", "blur"):
                fam_key = "blur_whole_clip"
            elif fam_prefix in ("reversion", "reverse"):
                fam_key = "reversal_whole"
            elif fam_prefix == "center_reverse":
                fam_key = "reversal_segment"
            else:
                fam_key = fam_prefix

        cadence_by_family[fam_key]["total"] += 1
        if cad_detected:
            cadence_by_family[fam_key]["detected"] += 1
            cadence_by_family[fam_key]["flagged"].append({
                "video": fn_key,
                "period": cad_info.get("period_frames"),
                "comb": cad_info.get("comb"),
                "peakiness": cad_info.get("peakiness"),
                "phase_contrast": cad_info.get("phase_contrast"),
            })

        # Check if negative video
        if fam_key in negative_groups:
            negative_groups[fam_key].append({
                "video": fn_key,
                "scene_id": scene_id,
                "duration": duration,
                "events_count": len(events),
                "events": events,
            })
            continue

        # If not in edited families, skip junction scoring
        if fam_key not in EDITED_FAMILIES:
            continue

        # Formulate ground truth junctions for this video
        # A video can have multiple label entries (e.g. deletion_clip_07 has 2 cuts)
        gt_junctions: List[Dict[str, Any]] = []

        for entry in label_entries:
            e_type = entry.get("edit_type", fam_key).lower()
            start_s = float(entry["edit_start_s"]) if entry.get("edit_start_s") else 0.0
            end_s = float(entry["edit_end_s"]) if entry.get("edit_end_s") else 0.0

            if e_type == "deletion":
                gt_junctions.append({
                    "family": "deletion",
                    "edit_type": "deletion",
                    "time_s": start_s,
                    "role": "cut",
                    "start_s": start_s,
                    "end_s": start_s,
                    "entry": entry,
                })
            elif e_type == "insertion":
                gt_junctions.append({
                    "family": "insertion",
                    "edit_type": "insertion",
                    "time_s": start_s,
                    "role": "start",
                    "start_s": start_s,
                    "end_s": end_s,
                    "entry": entry,
                })
                gt_junctions.append({
                    "family": "insertion",
                    "edit_type": "insertion",
                    "time_s": end_s,
                    "role": "end",
                    "start_s": start_s,
                    "end_s": end_s,
                    "entry": entry,
                })
            elif e_type == "duplication":
                gt_junctions.append({
                    "family": "duplication",
                    "edit_type": "duplication",
                    "time_s": start_s,
                    "role": "start",
                    "start_s": start_s,
                    "end_s": end_s,
                    "entry": entry,
                })
            elif e_type == "reversal_segment":
                gt_junctions.append({
                    "family": "reversal_segment",
                    "edit_type": "reversal_segment",
                    "time_s": start_s,
                    "role": "start",
                    "start_s": start_s,
                    "end_s": end_s,
                    "entry": entry,
                })
                gt_junctions.append({
                    "family": "reversal_segment",
                    "edit_type": "reversal_segment",
                    "time_s": end_s,
                    "role": "end",
                    "start_s": start_s,
                    "end_s": end_s,
                    "entry": entry,
                })

        junc_times = [j["time_s"] for j in gt_junctions]

        # Calculate chance baselines for this video across tolerances
        chance_by_tol: Dict[float, float] = {}
        for t in TOLS:
            ch = simulate_chance_baseline(duration, junc_times, len(events), tol=t, n_draws=1000)
            chance_by_tol[t] = ch
            family_stats[fam_key][t]["chance_sum"] += ch
            family_stats[fam_key][t]["chance_count"] += 1

        # Evaluate junctions against detected events for each tolerance
        # Track used events to identify extra events
        used_events_primary_tol: Set[int] = set()

        for junc in gt_junctions:
            t_junc = junc["time_s"]
            role = junc["role"]
            e_type = junc["edit_type"]

            junc_rec: Dict[str, Any] = {
                "video": fn_key,
                "family": fam_key,
                "scene_id": scene_id,
                "duration_s": duration,
                "junction_time_s": t_junc,
                "junction_role": role,
                "edit_type": e_type,
                "edit_start_s": junc["start_s"],
                "edit_end_s": junc["end_s"],
            }

            # Evaluate across each tolerance
            for t in TOLS:
                located = False
                type_correct = False
                best_ev_match = None
                best_err = 999.0

                for ev_idx, ev in enumerate(events):
                    ev_type = str(ev.get("edit_type", ev.get("type", ""))).lower()
                    ev_s = float(ev.get("start_time", 0.0))
                    ev_e = float(ev.get("end_time", ev_s))

                    # Event boundaries
                    boundaries = [ev_s] if abs(ev_e - ev_s) < 1e-4 else [ev_s, ev_e]
                    min_b_err = min(abs(b - t_junc) for b in boundaries)

                    if min_b_err <= t:
                        if min_b_err < best_err:
                            best_err = min_b_err
                            best_ev_match = (ev_idx, ev, min_b_err)

                if best_ev_match is not None:
                    located = True
                    matched_idx, matched_ev, _ = best_ev_match
                    matched_type = str(matched_ev.get("edit_type", matched_ev.get("type", ""))).lower()

                    if t == args.tol:
                        used_events_primary_tol.add(matched_idx)

                    # Type correctness rules
                    if e_type == "deletion":
                        if matched_type == "deletion":
                            type_correct = True
                    elif e_type == "insertion":
                        # Both start and end within tol for an insertion event
                        gt_s = junc["start_s"]
                        gt_e = junc["end_s"]
                        for ev in events:
                            cur_type = str(ev.get("edit_type", ev.get("type", ""))).lower()
                            if cur_type == "insertion":
                                cur_s = float(ev.get("start_time", 0.0))
                                cur_e = float(ev.get("end_time", cur_s))
                                if abs(cur_s - gt_s) <= t and abs(cur_e - gt_e) <= t:
                                    type_correct = True
                                    break
                    elif e_type == "duplication":
                        # A duplication event whose start is within tol
                        gt_s = junc["start_s"]
                        for ev in events:
                            cur_type = str(ev.get("edit_type", ev.get("type", ""))).lower()
                            if cur_type == "duplication":
                                cur_s = float(ev.get("start_time", 0.0))
                                if abs(cur_s - gt_s) <= t:
                                    type_correct = True
                                    break
                    elif e_type == "reversal_segment":
                        # Location only
                        type_correct = False

                t_str = f"{t:0.2f}".replace(".", "")
                junc_rec[f"located_tol_{t_str}"] = located
                junc_rec[f"type_correct_tol_{t_str}"] = type_correct

                # Update family stats
                family_stats[fam_key][t]["total_junctions"] += 1
                family_stats[fam_key][t]["all_scenes"].add(scene_id)
                if located:
                    family_stats[fam_key][t]["located_junctions"] += 1
                    family_stats[fam_key][t]["scene_located"].add(scene_id)
                if type_correct:
                    family_stats[fam_key][t]["type_correct_junctions"] += 1
                    family_stats[fam_key][t]["scene_type_correct"].add(scene_id)

            # Confusion matrix at primary tolerance
            matched_sys_type = "missed"
            matched_err_primary = None
            for ev in events:
                ev_type_str = str(ev.get("edit_type", ev.get("type", ""))).lower()
                ev_s = float(ev.get("start_time", 0.0))
                ev_e = float(ev.get("end_time", ev_s))
                boundaries = [ev_s] if abs(ev_e - ev_s) < 1e-4 else [ev_s, ev_e]
                min_b_err = min(abs(b - t_junc) for b in boundaries)
                if min_b_err <= args.tol:
                    if matched_err_primary is None or min_b_err < matched_err_primary:
                        matched_err_primary = min_b_err
                        matched_sys_type = ev_type_str

            confusion_matrix[e_type][matched_sys_type] += 1
            junc_rec["primary_detected_type"] = matched_sys_type
            junc_rec["timing_error_s"] = round(matched_err_primary, 3) if matched_err_primary is not None else ""

            junction_eval_records.append(junc_rec)

        # Extra events on edited clip at primary tol
        extra_count = len(events) - len(used_events_primary_tol)
        video_extra_events[fn_key] = max(0, extra_count)
        for t in TOLS:
            family_stats[fam_key][t]["extra_events"] += max(0, extra_count)

    # ─────────────────────────────────────────────────────────────────────────
    # 7. Write Detailed CSV Export
    # ─────────────────────────────────────────────────────────────────────────
    csv_fieldnames = [
        "video",
        "family",
        "scene_id",
        "duration_s",
        "junction_time_s",
        "junction_role",
        "edit_type",
        "edit_start_s",
        "edit_end_s",
        "located_tol_015",
        "type_correct_tol_015",
        "located_tol_030",
        "type_correct_tol_030",
        "located_tol_060",
        "type_correct_tol_060",
        "primary_detected_type",
        "timing_error_s",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        writer.writerows(junction_eval_records)
    print(f"\n[*] Exported detailed junction records: {out_csv}")

    # ─────────────────────────────────────────────────────────────────────────
    # 8. Generate Markdown Report & Terminal Output
    # ─────────────────────────────────────────────────────────────────────────
    md_lines: List[str] = []

    def P(line: str = "") -> None:
        md_lines.append(line)

    P(f"# Video Edit Detection Evaluation Report: Model Set `{model_set_short}` (`{model_set_dir}`)")
    P()
    P(f"- **Evaluation Timestamp**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    P(f"- **Model Set**: `{model_set_short}` (`{model_set_dir}`)")
    P(f"- **Videos Directory**: `{videos_dir}` ({len(video_file_map)} videos evaluated)")
    P(f"- **Labels File**: `{labels_path}` ({len(consistent_rows)} consistent, {len(doubtful_rows)} doubtful)")
    P(f"- **Primary Evaluation Tolerance**: `±{args.tol:.2f} s`")
    P()

    # ─────────────────────────────────────────────────────────────────────
    # Main Performance Table
    # ─────────────────────────────────────────────────────────────────────
    P("## 1. Junction Localization & Type Correctness Performance")
    P()
    P("Scoring follows strict benchmark protocol:")
    P("- **Deletion**: 1 junction at cut time.")
    P("- **Insertion**: 2 junctions (start and end). Type-correct requires an insertion event spanning both boundaries within tolerance.")
    P("- **Duplication**: 1 junction at start of second copy. Type-correct requires a duplication event starting within tolerance.")
    P("- **Reversal Segment**: 2 junctions (both ends evaluated for location only).")
    P("- **Confidence Intervals**: Exact Clopper-Pearson 95% CIs computed per independent scene.")
    P()

    headers = [
        "Family",
        "Junctions",
        "Scenes",
        "Tol (s)",
        "Located (count / %)",
        "Scene Loc CI (95%)",
        "Type-Correct (count / %)",
        "Scene Typ CI (95%)",
        "Chance Baseline",
    ]
    P("| " + " | ".join(headers) + " |")
    P("| " + " | ".join([":---"] + [":---:"] * (len(headers) - 1)) + " |")

    # Console summary table
    print("\n" + "=" * 115)
    print(f"       V4 EVALUATION SUMMARY: MODEL SET {model_set_short.upper()} ({model_set_dir})")
    print("=" * 115)
    print(f"{'Family':<18} | {'Tol':<6} | {'Located / Total':<18} | {'Scene Loc 95% CI':<20} | {'Type-Correct':<14} | {'Chance':<8}")
    print("-" * 115)

    for fam in EDITED_FAMILIES:
        for t in TOLS:
            st = family_stats[fam][t]
            tot_j = st["total_junctions"]
            loc_j = st["located_junctions"]
            typ_j = st["type_correct_junctions"]
            tot_sc = len(st["all_scenes"])
            loc_sc = len(st["scene_located"])
            typ_sc = len(st["scene_type_correct"])

            loc_pct = (loc_j / tot_j * 100.0) if tot_j > 0 else 0.0
            typ_pct = (typ_j / tot_j * 100.0) if tot_j > 0 else 0.0

            ci_loc = clopper_pearson(loc_sc, tot_sc)
            ci_typ = clopper_pearson(typ_sc, tot_sc)

            ch_avg = (st["chance_sum"] / st["chance_count"] * 100.0) if st["chance_count"] > 0 else 0.0

            fam_label = f"**{fam}**" if t == args.tol else fam
            t_tag = f"**±{t:.2f} s**" if t == args.tol else f"±{t:.2f} s"
            loc_str = f"{loc_j}/{tot_j} ({loc_pct:.1f}%)"
            typ_str = f"{typ_j}/{tot_j} ({typ_pct:.1f}%)" if fam != "reversal_segment" else "N/A (loc only)"
            ci_loc_str = f"[{ci_loc[0]*100:.1f}%, {ci_loc[1]*100:.1f}%]"
            ci_typ_str = f"[{ci_typ[0]*100:.1f}%, {ci_typ[1]*100:.1f}%]" if fam != "reversal_segment" else "N/A"
            ch_str = f"{ch_avg:.1f}%"

            row_cols = [
                fam_label,
                str(tot_j),
                str(tot_sc),
                t_tag,
                loc_str,
                ci_loc_str,
                typ_str,
                ci_typ_str,
                ch_str,
            ]
            P("| " + " | ".join(row_cols) + " |")

            if t == args.tol:
                print(f"{fam:<18} | ±{t:<4.2f} | {loc_str:<18} | {ci_loc_str:<20} | {typ_str:<14} | {ch_str:<8}")

    print("-" * 115)

    # ─────────────────────────────────────────────────────────────────────
    # Extra Events on Edited Clips
    # ─────────────────────────────────────────────────────────────────────
    P()
    P("### Extra Events on Edited Clips (at primary tolerance `±0.30 s`)")
    P()
    P("| Family | Clips Evaluated | Total Extra Events | Extra Events / Video |")
    P("| :--- | :---: | :---: | :---: |")
    for fam in EDITED_FAMILIES:
        fam_videos = [fn for fn, r_list in labels_by_video.items() if r_list and r_list[0].get("edit_type", "").lower() == fam]
        n_vids = len(fam_videos)
        ext_tot = sum(video_extra_events[fn] for fn in fam_videos)
        rate = (ext_tot / n_vids) if n_vids > 0 else 0.0
        P(f"| `{fam}` | {n_vids} | {ext_tot} | **{rate:.2f}** |")

    # ─────────────────────────────────────────────────────────────────────
    # Confusion Matrix Table
    # ─────────────────────────────────────────────────────────────────────
    P()
    P("## 2. Event Type Confusion Matrix (at primary tolerance `±0.30 s`)")
    P()
    P("Shows system classification outcomes for each labelled ground truth edit type:")
    P()

    sys_types = ["deletion", "scene_cut", "insertion", "duplication", "frame_drop", "missed"]
    P("| Labelled Edit Type | " + " | ".join(f"`{st}`" for st in sys_types) + " | Total Junctions |")
    P("| :--- | " + " | ".join([":---:"] * len(sys_types)) + " | :---: |")

    print("\nConfusion Matrix (at tol ±0.30 s):")
    print(f"{'Labelled Type':<20} | " + " | ".join(f"{st:<10}" for st in sys_types) + " | Total")
    print("-" * 95)

    for gt_type in EDITED_FAMILIES:
        counts = [confusion_matrix[gt_type][st] for st in sys_types]
        tot = sum(counts)
        P(f"| **{gt_type}** | " + " | ".join(str(c) for c in counts) + f" | **{tot}** |")
        print(f"{gt_type:<20} | " + " | ".join(f"{c:<10d}" for c in counts) + f" | {tot}")

    print("-" * 95)

    # ─────────────────────────────────────────────────────────────────────
    # Negatives for Cut Detectors
    # ─────────────────────────────────────────────────────────────────────
    P()
    P("## 3. False Alarm Rates on Negative Groups (Invariance Testing)")
    P()
    P("Videos in these negative groups contain whole-clip transformations without temporal edit junctions:")
    P()
    P("| Negative Group | Description | Videos | Clean Videos (0 events) | Videos with FA (>=1) | Total FA Events | Events / Video |")
    P("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    print("\nNegative Evaluation Groups (Cut Detector False Alarms):")
    print(f"{'Group':<26} | {'Videos':<8} | {'Clean':<8} | {'With FA':<8} | {'Total FA':<10} | {'Events/Vid'}")
    print("-" * 80)

    for neg_grp, v_list in negative_groups.items():
        n_vids = len(v_list)
        tot_ev = sum(v["events_count"] for v in v_list)
        clean_vids = sum(1 for v in v_list if v["events_count"] == 0)
        fa_vids = sum(1 for v in v_list if v["events_count"] > 0)
        rate = (tot_ev / n_vids) if n_vids > 0 else 0.0

        desc = (
            "Natural lighting step / exposure changes"
            if neg_grp == "natural_lighting_change"
            else ("Whole-clip Gaussian spatial blur" if neg_grp == "blur_whole_clip" else "Whole-clip time-reversal")
        )
        P(f"| `{neg_grp}` | {desc} | {n_vids} | {clean_vids}/{n_vids} ({clean_vids/n_vids*100:.1f}%) | {fa_vids} | {tot_ev} | **{rate:.2f}** |")
        print(f"{neg_grp:<26} | {n_vids:<8d} | {clean_vids:<8d} | {fa_vids:<8d} | {tot_ev:<10d} | {rate:.2f}")

    print("-" * 80)

    # ─────────────────────────────────────────────────────────────────────
    # Cadence Negatives
    # ─────────────────────────────────────────────────────────────────────
    P()
    P("## 4. Cadence (Periodic Frame Removal) Negatives Check")
    P()
    P("All V4 videos are clean from periodic frame removal; any detection by `cadence_v2` is a false alarm.")
    P()
    P("| Video Group | Total Videos | Cadence False Alarms | False Alarm Rate |")
    P("| :--- | :---: | :---: | :---: |")

    tot_cad_vids = sum(info["total"] for info in cadence_by_family.values())
    tot_cad_flagged = sum(info["detected"] for info in cadence_by_family.values())

    all_flagged_files: List[Dict[str, Any]] = []
    for grp, info in sorted(cadence_by_family.items()):
        rate_str = f"{(info['detected'] / info['total'] * 100.0):.1f}%" if info["total"] > 0 else "0.0%"
        P(f"| `{grp}` | {info['total']} | {info['detected']} | {rate_str} |")
        all_flagged_files.extend(info["flagged"])

    tot_cad_rate = (tot_cad_flagged / tot_cad_vids * 100.0) if tot_cad_vids > 0 else 0.0
    P(f"| **TOTAL** | **{tot_cad_vids}** | **{tot_cad_flagged}** | **{tot_cad_rate:.1f}%** |")
    P()

    if all_flagged_files:
        P("### Cadence Flagged Files:")
        for fl in all_flagged_files:
            P(f"- `{fl['video']}`: Period `P={fl['period']}`, Comb={fl['comb']:.3f}, Peakiness={fl['peakiness']:.3f}, Phase={fl['phase_contrast']:.4f}")
    else:
        P("✅ **Zero cadence false alarms**: 0/39 videos flagged across all V4 categories.")

    # ─────────────────────────────────────────────────────────────────────
    # Doubtful Rows
    # ─────────────────────────────────────────────────────────────────────
    P()
    P("## 5. Doubtful Rows in Labels")
    P()
    if doubtful_rows:
        P(f"Found {len(doubtful_rows)} rows marked as `DOUBTFUL` in `{labels_path.name}` (excluded from primary evaluation):")
        P()
        P("| Filename | Edit Type | Start (s) | End (s) | Notes |")
        P("| :--- | :--- | :---: | :---: | :--- |")
        for dr in doubtful_rows:
            P(f"| `{dr.get('filename')}` | `{dr.get('edit_type')}` | {dr.get('edit_start_s')} | {dr.get('edit_end_s')} | {dr.get('notes')} |")
    else:
        P("No rows were marked as `DOUBTFUL` in `labels_clean.csv`. All 39 video annotations are consistent.")

    # ─────────────────────────────────────────────────────────────────────
    # Execution Timings & Performance
    # ─────────────────────────────────────────────────────────────────────
    P()
    P("## 6. Execution Speed & NFR-02 Compliance")
    P()
    P("| Video Workload | Duration | Elapsed Time | Time / min Video | NFR-02 (<30s/min) | Decode (s) | Features (s) | Models (s) | Cadence (s) |")
    P("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    time_per_min_list: List[float] = []
    elapsed_list: List[float] = []

    for fn_key in sorted(video_file_map.keys()):
        dur = float(analysis_cache[fn_key].get("summary", {}).get("duration_seconds", 15.0))
        t_info = timings_cache[fn_key]
        el = t_info["elapsed_s"]
        elapsed_list.append(el)
        st = t_info["stage_timings"]

        t_per_min = (el / dur * 60.0) if dur > 0 else 0.0
        time_per_min_list.append(t_per_min)
        status = "**PASS**" if t_per_min < 30.0 else "**FAIL**"

        P(f"| `{fn_key}` | {dur:.2f}s | {el:.2f}s | **{t_per_min:.2f}s** | {status} | {st.get('decode_s', 0):.2f}s | {st.get('features_s', 0):.2f}s | {st.get('models_s', 0):.2f}s | {st.get('cadence_s', 0):.2f}s |")

    med_t = float(np.median(elapsed_list)) if elapsed_list else 0.0
    med_t_per_min = float(np.median(time_per_min_list)) if time_per_min_list else 0.0

    P()
    P(f"- **Median Execution Time**: `{med_t:.2f} s`")
    P(f"- **Median Time per Minute of Video**: `{med_t_per_min:.2f} s / min` (NFR-02 Target: `< 30 s / min`)")

    # ─────────────────────────────────────────────────────────────────────
    # Limitations Section
    # ─────────────────────────────────────────────────────────────────────
    P()
    P("## 7. Limitations")
    P()
    P("1. **Labels Inferred by Agent**: Ground truth labels were inferred algorithmically by an agent and have not yet been manually verified by the dataset author (pending partner confirmation).")
    P("2. **Synthetic FFmpeg Scripts**: Edits were generated using programmatic ffmpeg scripts produced by one person using a single encoder, which may not capture full human editing variability.")
    P("3. **Clip Durations**: Clips are relatively short (~15 s), limiting long-range temporal context and multi-scale cadence validation.")
    P("4. **Sample Size & Scene Sharing**: Sample sizes per edit family are modest ($N=6\\text{--}7$ per family), and source scenes are shared across multiple edit families, meaning scenes are not statistically independent across families.")
    P("5. **Zero Tuning on V4**: V4 real edits data was strictly held out and not used for any feature tuning, model training, threshold calibration, or hyperparameter selection.")

    # Write Markdown file
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\n[*] Exported full evaluation report: {out_md}\n")


if __name__ == "__main__":
    main()
