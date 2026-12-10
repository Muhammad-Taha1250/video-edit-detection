#!/usr/bin/env python3
"""
run_demo_set_14.py
Item C: Runs 12 held-out dataset videos (excluding px_01.mp4 and px_22.mp4 which have
periodic source duplicates) + 2 non-dataset real camera clips through Flask /analyze
in balanced mode (MODEL_SET=v5_twostage, THRESHOLD_MODE=balanced).
"""

from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

os.environ["MODEL_SET"] = "v5_twostage"
os.environ["THRESHOLD_MODE"] = "balanced"
os.environ["MAX_DURATION_SEC"] = "60"

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.app import app

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
BALANCED_DIR = AI_SERVICE_DIR / "dataset" / "generated_balanced"
SOURCES_REAL_DIR = AI_SERVICE_DIR / "dataset" / "sources_real"
OUT_JSON = AI_SERVICE_DIR / "models" / "v5_htvd" / "report" / "demo_set_14_results.json"


def select_12_demo_videos() -> list[dict]:
    m = pd.read_csv(MANIFEST_PATH)
    # Exclude periodic-duplicate sources (px_01.mp4, px_22.mp4) and classroom1.MOV
    excl = {"px_01.mp4", "px_22.mp4", "classroom1.MOV"}
    m_bal = m[m["path"].str.contains("generated_balanced") & (~m["source_id"].isin(excl))].copy()
    m_bal = m_bal.drop_duplicates(subset=["video"])

    quotas = [
        ("authentic", 2),
        ("insertion", 3),
        ("scene_cut", 3),
        ("duplication", 2),
        ("deletion", 1),
        ("frame_drop", 1),
    ]
    picked = []
    used_sources = set()

    for et, q in quotas:
        sub = m_bal[m_bal["edit_type"] == et].copy()
        # Prefer external + htvd_master mix and avoid repeating source_id where possible
        ext_sub = sub[sub["domain"] == "external"].drop_duplicates(subset=["source_id"])
        mas_sub = sub[sub["domain"] == "htvd_master"].drop_duplicates(subset=["source_id"])
        ordered = pd.concat([ext_sub, mas_sub, sub], ignore_index=True).drop_duplicates(subset=["video"])

        count = 0
        for _, row in ordered.iterrows():
            vpath = BALANCED_DIR / row["video"]
            if not vpath.exists():
                continue
            # Try distinct sources first
            if row["source_id"] in used_sources and len(ordered) > q:
                continue
            picked.append({
                "video_path": str(vpath.resolve()),
                "filename": row["video"],
                "source_id": row["source_id"],
                "domain": row["domain"],
                "fold": int(row["fold"]),
                "true_label": et,
                "subtype": str(row.get("subtype", "")),
                "dataset_origin": "held_out_dataset_clean_source",
            })
            used_sources.add(row["source_id"])
            count += 1
            if count == q:
                break

        if count < q:
            # Fallback if distinct sources exhausted
            for _, row in ordered.iterrows():
                if any(p["filename"] == row["video"] for p in picked):
                    continue
                vpath = BALANCED_DIR / row["video"]
                if not vpath.exists():
                    continue
                picked.append({
                    "video_path": str(vpath.resolve()),
                    "filename": row["video"],
                    "source_id": row["source_id"],
                    "domain": row["domain"],
                    "fold": int(row["fold"]),
                    "true_label": et,
                    "subtype": str(row.get("subtype", "")),
                    "dataset_origin": "held_out_dataset_clean_source",
                })
                count += 1
                if count == q:
                    break

    return picked


def main():
    print("=" * 80)
    print("ITEM C: LIVE /analyze DEMO SET (12 CLEAN-SOURCE + 2 NON-DATASET CLIPS)")
    print("=" * 80)

    demo_items = select_12_demo_videos()
    # Add 2 non-dataset real camera clips (not used as any source_id in the 1,807 manifest)
    for extra_name in ["src_06.MOV", "src_07.MOV"]:
        p = SOURCES_REAL_DIR / extra_name
        assert p.exists(), f"Missing non-dataset clip {p}"
        demo_items.append({
            "video_path": str(p.resolve()),
            "filename": extra_name,
            "source_id": extra_name,
            "domain": "non_dataset_real_camera",
            "fold": -1,
            "true_label": "authentic",
            "subtype": "raw_handheld_1080p",
            "dataset_origin": "outside_1807_dataset",
        })

    assert len(demo_items) == 14, f"Expected 14 clips, got {len(demo_items)}"

    client = app.test_client()
    h_resp = client.get("/health")
    assert h_resp.status_code == 200
    print("/health:", h_resp.get_json())

    results = []
    for idx, item in enumerate(demo_items, 1):
        post_resp = client.post(
            "/analyze",
            json={"video_path": item["video_path"], "threshold_mode": "balanced"},
        )
        assert post_resp.status_code in (200, 202), f"/analyze failed for {item['filename']}: {post_resp.data}"
        job_id = post_resp.get_json()["job_id"]

        res_payload = None
        for _ in range(240):
            time.sleep(0.25)
            jresp = client.get(f"/jobs/{job_id}")
            assert jresp.status_code == 200
            jdata = jresp.get_json()
            if jdata["status"] == "completed":
                res_payload = jdata["result"]
                break
            if jdata["status"] == "failed":
                raise RuntimeError(f"Job {job_id} failed: {jdata.get('error')}")

        assert res_payload is not None, f"Timed out waiting for {item['filename']}"

        verdict = res_payload["verdict"]
        edit_type = res_payload["edit_type"]
        raw_type = res_payload.get("raw_edit_type", edit_type)
        rel = res_payload.get("reliability", "n/a")
        conf = res_payload["confidence"]
        st = res_payload["start_frame"]
        en = res_payload["end_frame"]
        mode = res_payload["threshold_mode"]

        # Verify frame endpoint works for first extracted frame
        imgs = res_payload.get("extracted_frame_images", [])
        if imgs:
            fresp = client.get(imgs[0])
            assert fresp.status_code == 200

        rec = {
            **item,
            "verdict": verdict,
            "pred_edit_type": edit_type,
            "raw_edit_type": raw_type,
            "type_uncertain": res_payload.get("type_uncertain", False),
            "reliability": rel,
            "confidence": conf,
            "start_frame": st,
            "end_frame": en,
            "threshold_mode": mode,
            "candidates_evaluated": res_payload.get("candidates_evaluated", 0),
            "n_extracted_images": len(imgs),
        }
        results.append(rec)
        print(
            f"[{idx:2d}/14] {item['filename'][:34]:34s} | True: {item['true_label']:11s} | "
            f"Verdict: {verdict:9s} | Pred: {edit_type:13s} | Rel: {rel:6s} | Conf: {conf:.3f} | [{st}:{en}]"
        )

    ds12 = [r for r in results if r["dataset_origin"] == "held_out_dataset_clean_source"]
    ext2 = [r for r in results if r["dataset_origin"] == "outside_1807_dataset"]
    ds12_verdict_ok = sum(
        1 for r in ds12
        if (r["true_label"] == "authentic" and r["verdict"] == "authentic")
        or (r["true_label"] != "authentic" and r["verdict"] == "tampered")
    )
    ds12_type_ok = sum(
        1 for r in ds12
        if r["pred_edit_type"] == r["true_label"]
        or (r["true_label"] == "frame_drop" and r["raw_edit_type"] == "frame_drop")
    )
    ext2_ok = sum(1 for r in ext2 if r["verdict"] == "authentic")

    print("\n" + "=" * 80)
    print("DEMO SET SUMMARY")
    print("=" * 80)
    print(f"12 Dataset Clips: Binary Verdict Correct = {ds12_verdict_ok}/12 | Type Match (incl. raw_type) = {ds12_type_ok}/12")
    print(f" 2 Non-Dataset Clips (src_06.MOV, src_07.MOV): Clean Authentic = {ext2_ok}/2")

    out = {"results": results, "ds12_verdict_correct": ds12_verdict_ok, "ds12_type_correct": ds12_type_ok, "ext2_clean_correct": ext2_ok}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved demo results to {OUT_JSON}")


if __name__ == "__main__":
    main()
