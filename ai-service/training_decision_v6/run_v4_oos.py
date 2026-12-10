"""Item 4: Read-only out-of-scope check on V4 dimmed (3) and reversal (7 center_reverse + 5 reversion = 12) clips
under frozen v6 (balanced mode). Also checks 08_possible_edit_low_conf_clean.mp4 for DEMO_SCRIPT.md verification."""
import os, sys, json, shutil
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

os.environ["MODEL_SET"] = "v5_twostage"
os.environ["DECISION_VERSION"] = "v6"
AI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI))

V4_DIR = Path("/Users/tahasmacbook/fyp_data/v4_real_edits/videos")
OUT = Path(__file__).resolve().parent


def work(path_str: str):
    os.environ["MODEL_SET"] = "v5_twostage"
    os.environ["DECISION_VERSION"] = "v6"
    from service import inference as inf
    p = Path(path_str)
    jid = f"oos_v6_{p.stem}"
    r = inf.analyze_video(p, job_id=jid, threshold_mode="balanced")
    shutil.rmtree(AI / "extracted_frames" / jid, ignore_errors=True)
    name = p.name
    if name.startswith("dimmed_"):
        group = "dimmed"
    elif name.startswith("center_reverse_"):
        group = "center_reverse"
    elif name.startswith("reversion_"):
        group = "reversion_whole"
    else:
        group = "demo_check"
    return {
        "file": name,
        "group": group,
        "verdict": r["verdict"],
        "edit_type": r["edit_type"],
        "raw_edit_type": r.get("raw_edit_type"),
        "confidence": r["confidence"],
        "reliability": r["reliability"],
        "start_frame": r["start_frame"],
        "end_frame": r["end_frame"],
        "rule": r.get("decision_rule"),
    }


if __name__ == "__main__":
    clips = sorted(
        list(V4_DIR.glob("dimmed_*.mov"))
        + list(V4_DIR.glob("center_reverse_*.mov"))
        + list(V4_DIR.glob("reversion_*.mov"))
    )
    demo_unc = Path("/Users/tahasmacbook/fyp_data/demo_videos/08_possible_edit_low_conf_clean.mp4")
    all_paths = [str(p) for p in clips] + ([str(demo_unc)] if demo_unc.exists() else [])
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(work, all_paths))

    oos = [r for r in res if r["group"] != "demo_check"]
    demo = [r for r in res if r["group"] == "demo_check"]
    summary = {
        "n_total": len(oos),
        "overall_edit_type": dict(Counter(r["edit_type"] for r in oos)),
        "overall_raw_edit_type": dict(Counter(r["raw_edit_type"] for r in oos)),
        "by_group_edit_type": {
            g: dict(Counter(r["edit_type"] for r in oos if r["group"] == g))
            for g in ("dimmed", "center_reverse", "reversion_whole")
        },
        "by_group_raw_edit_type": {
            g: dict(Counter(r["raw_edit_type"] for r in oos if r["group"] == g))
            for g in ("dimmed", "center_reverse", "reversion_whole")
        },
        "per_clip": oos,
        "demo_uncertain_check": demo,
    }
    json.dump(summary, open(OUT / "v4_oos_v6_results.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_clip"}, indent=2))
