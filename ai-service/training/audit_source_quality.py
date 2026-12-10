#!/usr/bin/env python3
"""
audit_source_quality.py
Item B: Source Quality Scan (Read-Only, No Retraining).
1. Verifies px_01.mp4 on 3 non-overlapping windows outside frames 70-90
   (e.g., frames 0-60, 200-260, 400-460).
2. Scans all source scenes in full_dataset_manifest.csv and sources_real/:
   - External clips decoded from ai-service/dataset/sources_real/ (at least 200 frames resized to 320x180).
   - HTVD disk/master scenes from one clean cached .npz in cache_htvd/ or cache_balanced/.
   Flags sources with periodic duplicate frames (regular near-zero consecutive differences).
3. Counts how many synthetic videos (external + htvd_master) came from affected sources,
   broken down by edit_type, and reports label impact.
"""

from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
SOURCES_REAL_DIR = AI_SERVICE_DIR / "dataset" / "sources_real"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"
REPORT_PATH = AI_SERVICE_DIR / "models" / "v5_htvd" / "report" / "source_quality_audit.json"


def compute_video_mads(vpath: Path, max_frames: int = 500) -> np.ndarray:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return np.array([], dtype=np.float32)
    mads = []
    prev = None
    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = 320.0 / max(h, w)
        nw = max(2, int(round(w * scale / 2) * 2))
        nh = max(2, int(round(h * scale / 2) * 2))
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            mads.append(float(np.mean(np.abs(small - prev))))
        prev = small
        idx += 1
    cap.release()
    return np.array(mads, dtype=np.float32)


def analyze_periodic_duplicates(mads: np.ndarray) -> dict:
    if len(mads) < 30:
        return {"status": "too_short", "n_pairs": len(mads), "periodic": False}
    med_mad = float(np.median(mads))
    mean_mad = float(np.mean(mads))
    thresh = max(0.5, 0.15 * med_mad) if med_mad > 1.0 else 0.05
    near_zero_idx = [int(i) for i, val in enumerate(mads) if val < thresh]
    frac_near_zero = len(near_zero_idx) / len(mads)

    if med_mad <= 1.0:
        # Static scene: report low motion separately, check if regular dips exist
        dips_idx = [int(i) for i, val in enumerate(mads) if val < 0.05]
        return {
            "status": "static_scene",
            "n_pairs": int(len(mads)),
            "median_mad": round(med_mad, 4),
            "mean_mad": round(mean_mad, 4),
            "near_zero_count": int(len(dips_idx)),
            "near_zero_frac": round(len(dips_idx) / len(mads), 4),
            "periodic": False,
            "period": None,
            "regularity": 0.0,
        }

    # Moving/active scene: test if near_zero_idx occurs at a regular period p in {2,3,4,5,6,8,10}
    if frac_near_zero < 0.10 or len(near_zero_idx) < 4:
        return {
            "status": "normal_moving",
            "n_pairs": int(len(mads)),
            "median_mad": round(med_mad, 4),
            "mean_mad": round(mean_mad, 4),
            "near_zero_count": int(len(near_zero_idx)),
            "near_zero_frac": round(frac_near_zero, 4),
            "periodic": False,
            "period": None,
            "regularity": 0.0,
        }

    gaps = [near_zero_idx[k + 1] - near_zero_idx[k] for k in range(len(near_zero_idx) - 1)]
    best_p = None
    best_reg = 0.0
    for p in [2, 3, 4, 5, 6, 8, 10]:
        hits = sum(1 for g in gaps if g == p or (g > 0 and g % p == 0 and g <= 3 * p))
        reg = hits / max(1, len(gaps))
        if reg > best_reg:
            best_reg = reg
            best_p = p

    is_periodic = bool(best_reg >= 0.60)
    return {
        "status": "periodic_duplicates" if is_periodic else "irregular_low_diffs",
        "n_pairs": int(len(mads)),
        "median_mad": round(med_mad, 4),
        "mean_mad": round(mean_mad, 4),
        "near_zero_count": int(len(near_zero_idx)),
        "near_zero_frac": round(frac_near_zero, 4),
        "periodic": is_periodic,
        "period": int(best_p) if best_p is not None else None,
        "regularity": round(float(best_reg), 4),
        "sample_indices": near_zero_idx[:15],
    }


def main():
    print("=" * 80)
    print("ITEM B: SOURCE QUALITY SCAN & PX_01 TELECINE VERIFICATION")
    print("=" * 80)

    # 1. Verify px_01.mp4 on 3 non-overlapping windows outside frames 70-90
    px01_path = SOURCES_REAL_DIR / "px_01.mp4"
    px01_mads = compute_video_mads(px01_path, max_frames=500)
    windows = [(0, 60), (200, 260), (400, 460)]
    px01_windows_report = []
    print("\n1. Verification of px_01.mp4 across 3 windows (outside 70-90):")
    for lo, hi in windows:
        sub = px01_mads[lo:hi]
        dup_idx = [int(lo + i) for i, v in enumerate(sub) if v < 0.5]
        dup_vals = [round(float(sub[i]), 3) for i, v in enumerate(sub) if v < 0.5]
        non_dup = [float(v) for v in sub if v >= 0.5]
        mods = Counter(idx % 5 for idx in dup_idx)
        win_info = {
            "window": f"{lo}-{hi}",
            "n_pairs": int(len(sub)),
            "dup_count_mad_lt_0.5": int(len(dup_idx)),
            "dup_indices": dup_idx,
            "dup_mads": dup_vals,
            "mod5_counts": dict(mods),
            "median_non_dup_mad": round(float(np.median(non_dup)), 3) if non_dup else 0.0,
        }
        px01_windows_report.append(win_info)
        print(
            f"  Window [{lo:3d}..{hi:3d}]: {len(dup_idx)}/{len(sub)} duplicates (MAD<0.5) | "
            f"mod5={dict(mods)} | dup_mads[:6]={dup_vals[:6]} | non-dup med MAD={win_info['median_non_dup_mad']}"
        )

    # 2. Scan all source_ids in manifest + any raw sources_real files
    m = pd.read_csv(MANIFEST_PATH)
    unique_sources = sorted(m["source_id"].dropna().unique().tolist())
    raw_files = sorted([p.name for p in SOURCES_REAL_DIR.glob("*") if not p.name.startswith(".")])
    all_source_names = sorted(set(unique_sources) | set(raw_files))

    print(f"\n2. Scanning {len(unique_sources)} manifest source_ids (+ {len(set(raw_files) - set(unique_sources))} extra files in sources_real)...")

    source_results = []
    for sid in all_source_names:
        raw_p = SOURCES_REAL_DIR / sid
        method = None
        mads = np.array([], dtype=np.float32)

        if raw_p.exists():
            mads = compute_video_mads(raw_p, max_frames=240)
            method = f"raw_video:{raw_p.name}"
        else:
            # Find a clean cached .npz for this source_id (prefer htvd_disk authentic, then htvd_master clean)
            sub_m = m[(m["source_id"] == sid) & (m["edit_type"] == "authentic")]
            if len(sub_m) == 0:
                sub_m = m[m["source_id"] == sid]
            for _, row in sub_m.iterrows():
                stem = Path(row["video"]).stem
                for cache_dir in [CACHE_HTVD, CACHE_BALANCED]:
                    npz_p = cache_dir / f"{stem}.npz"
                    if npz_p.exists():
                        data = np.load(npz_p, allow_pickle=True)
                        feats = data["features_27"] if "features_27" in data else data.get("features")
                        if feats is not None and len(feats) >= 30:
                            mads = feats[:, 2].astype(np.float32)
                            method = f"cached_clean_npz:{npz_p.name}"
                            break
                if len(mads) > 0:
                    break

        analysis = analyze_periodic_duplicates(mads) if len(mads) > 0 else {"status": "no_cache_or_raw", "periodic": False}
        domains = sorted(m[m["source_id"] == sid]["domain"].unique().tolist()) if sid in unique_sources else ["non_dataset_raw"]
        folds = sorted(m[m["source_id"] == sid]["fold"].unique().tolist()) if sid in unique_sources else []

        rec = {
            "source_id": sid,
            "domains": domains,
            "folds": [int(f) for f in folds],
            "method": method,
            **analysis,
        }
        source_results.append(rec)

    affected = [r for r in source_results if r.get("periodic")]
    static_sources = [r for r in source_results if r.get("status") == "static_scene"]
    unscanned = [r for r in source_results if r.get("status") in ("no_cache_or_raw", "too_short")]

    print(f"\nScan summary across {len(source_results)} total sources ({len(unique_sources)} in manifest):")
    print(f"  Normal moving sources:           {sum(1 for r in source_results if r.get('status') == 'normal_moving')}")
    print(f"  Static tripod scenes (med<=1.0): {len(static_sources)}")
    print(f"  Irregular low diffs:             {sum(1 for r in source_results if r.get('status') == 'irregular_low_diffs')}")
    print(f"  PERIODIC DUPLICATES FLAGGED:     {len(affected)}")
    if unscanned:
        print(f"  Unscanned / missing cache:       {[u['source_id'] for u in unscanned]}")

    print("\nAffected Sources with Periodic Duplicate Frames:")
    for r in affected:
        print(
            f"  - {r['source_id']:20s} | domains={r['domains']} | folds={r['folds']} | "
            f"period={r['period']} | dup_frac={r['near_zero_frac']*100:.1f}% | regularity={r['regularity']*100:.1f}% | "
            f"med_MAD={r['median_mad']} | sample_idx={r.get('sample_indices', [])[:10]}"
        )

    # Check static scenes with unusual periodic dips just in case
    static_dips = [r for r in static_sources if r.get("near_zero_frac", 0) > 0.10]
    print(f"\nStatic HTVD scenes with >10% near-zero (<0.05) transitions (static/frozen cameras): {len(static_dips)}")
    for r in static_dips[:10]:
        print(f"  (static) {r['source_id']:20s} | med_MAD={r['median_mad']} | near_zero_frac={r['near_zero_frac']*100:.1f}%")

    # 3. Count affected synthetic videos in manifest
    affected_sids = {r["source_id"] for r in affected}
    m_unique = m.drop_duplicates(subset=["video"]).copy()
    synth_df = m_unique[m_unique["domain"].isin(["external", "htvd_master"])]
    affected_synth = synth_df[synth_df["source_id"].isin(affected_sids)]
    affected_all = m_unique[m_unique["source_id"].isin(affected_sids)]

    print(f"\n3. Synthetic Videos Derived from Affected Sources:")
    print(f"  Total unique manifest rows:             {len(m_unique)}")
    print(f"  Total unique synthetic videos:          {len(synth_df)}")
    print(f"  Affected synthetic videos (unique):     {len(affected_synth)} ({len(affected_synth)/max(1,len(synth_df))*100:.1f}% of synthetic)")
    print(f"  Breakdown by source_id and edit_type:")
    if len(affected_synth) > 0:
        ct = pd.crosstab(affected_synth["source_id"], affected_synth["edit_type"], margins=True)
        print(ct)
        by_type = affected_synth["edit_type"].value_counts().to_dict()
    else:
        by_type = {}

    out = {
        "px01_windows": px01_windows_report,
        "total_sources_scanned": len(source_results),
        "manifest_unique_sources": len(unique_sources),
        "affected_sources": affected,
        "affected_synthetic_total": int(len(affected_synth)),
        "total_synthetic_unique": int(len(synth_df)),
        "affected_synthetic_by_edit_type": {k: int(v) for k, v in by_type.items()},
        "affected_all_manifest_rows": int(len(affected_all)),
        "static_sources_count": len(static_sources),
        "unscanned_sources": [u["source_id"] for u in unscanned],
        "all_source_results": source_results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved audit report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
