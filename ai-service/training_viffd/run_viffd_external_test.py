#!/usr/bin/env python3
"""
run_viffd_external_test.py
Item E2: Runs the FROZEN v5_twostage model ONCE on the VIFFD Testing Data split
(/Users/tahasmacbook/fyp_data/external/viffd/Testing Data) and compares against
ground-truth labels from ai-service/training_viffd/viffd_manifest.csv.
"""

from __future__ import annotations
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

os.environ["MODEL_SET"] = "v5_twostage"
os.environ["THRESHOLD_MODE"] = "balanced"

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import analyze_video

VIFFD_TEST_DIR = Path("/Users/tahasmacbook/fyp_data/external/viffd/Testing Data")
VIFFD_MANIFEST = Path(__file__).resolve().parent / "viffd_manifest.csv"
OUT_JSON = Path(__file__).resolve().parent / "viffd_frozen_eval_results.json"


def main():
    print("=" * 80)
    print("ITEM E2: FROZEN MODEL ONE-TIME EVALUATION ON VIFFD TESTING DATA")
    print("=" * 80)

    df = pd.read_csv(VIFFD_MANIFEST)
    test_df = df[df["split"] == "test"].copy()
    print(f"Loaded {len(test_df)} test entries from {VIFFD_MANIFEST}")
    print("Test split tamper_type distribution:", test_df["tamper_type"].value_counts().to_dict())

    results = []
    for _, row in test_df.iterrows():
        fname = row["filename"]
        true_type = row["tamper_type"]
        if true_type == "clean":
            canonical_true = "authentic"
        else:
            canonical_true = true_type  # duplication or unknown

        vpath = VIFFD_TEST_DIR / fname
        if not vpath.exists():
            raise FileNotFoundError(f"VIFFD test video missing or inaccessible: {vpath}")

        res = analyze_video(vpath, threshold_mode="balanced")
        pred_verdict = res["verdict"]
        pred_type = res["edit_type"]
        conf = res["confidence"]
        st = res["start_frame"]
        en = res["end_frame"]
        rel = res.get("reliability", "n/a")

        if canonical_true == "unknown":
            type_match = None
        else:
            type_match = bool(pred_type == canonical_true)

        rec = {
            "filename": fname,
            "manifest_tamper_type": true_type,
            "canonical_true": canonical_true,
            "paste_start_frame": str(row.get("paste_start_frame", "")),
            "paste_end_frame": str(row.get("paste_end_frame", "")),
            "leakage_status": str(row.get("leakage_status", "")),
            "verdict": pred_verdict,
            "pred_edit_type": pred_type,
            "reliability": rel,
            "confidence": conf,
            "pred_start_frame": st,
            "pred_end_frame": en,
            "threshold_mode": res.get("threshold_mode", "balanced"),
            "type_correct": type_match,
        }
        results.append(rec)
        print(
            f"  {fname[:46]:46s} | True: {canonical_true:11s} | Pred: {pred_type:13s} "
            f"({pred_verdict}, rel={rel}, conf={conf:.3f}, [{st}:{en}])"
        )

    # Summarize labeled subset (duplication=4, original/authentic=2) + unknown (4)
    labeled = [r for r in results if r["canonical_true"] != "unknown"]
    dup_rows = [r for r in labeled if r["canonical_true"] == "duplication"]
    clean_rows = [r for r in labeled if r["canonical_true"] == "authentic"]
    unk_rows = [r for r in results if r["canonical_true"] == "unknown"]

    dup_flagged = sum(1 for r in dup_rows if r["verdict"] == "tampered")
    dup_exact = sum(1 for r in dup_rows if r["pred_edit_type"] == "duplication")
    clean_correct = sum(1 for r in clean_rows if r["pred_edit_type"] == "authentic")
    clean_fa = sum(1 for r in clean_rows if r["verdict"] == "tampered")

    print("\n" + "=" * 80)
    print("VIFFD TESTING DATA SUMMARY (TYPE-CORRECT WITH COUNTS)")
    print("=" * 80)
    print(f"  duplication (n={len(dup_rows)}): Flagged={dup_flagged}/{len(dup_rows)} | Type-Correct={dup_exact}/{len(dup_rows)}")
    print(f"  original/authentic (n={len(clean_rows)}): Correct={clean_correct}/{len(clean_rows)} | False Alarms={clean_fa}/{len(clean_rows)}")
    print(f"  insertion (n=0): 0 labeled clips present in VIFFD Testing Data")
    print(f"  deletion  (n=0): 0 labeled clips present in VIFFD Testing Data")
    print(f"  unknown   (n={len(unk_rows)}, Canon unlabeled): preds={dict(Counter(r['pred_edit_type'] for r in unk_rows))}")

    summary = {
        "results": results,
        "counts": {
            "total_test_files": len(results),
            "duplication_total": len(dup_rows),
            "duplication_flagged": dup_flagged,
            "duplication_type_correct": dup_exact,
            "authentic_total": len(clean_rows),
            "authentic_correct": clean_correct,
            "authentic_fa": clean_fa,
            "insertion_total": 0,
            "deletion_total": 0,
            "unknown_total": len(unk_rows),
            "unknown_pred_dist": dict(Counter(r["pred_edit_type"] for r in unk_rows)),
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved VIFFD evaluation results to {OUT_JSON}")


if __name__ == "__main__":
    main()
