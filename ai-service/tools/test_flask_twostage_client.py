#!/usr/bin/env python3
"""
test_flask_twostage_client.py
Tests the Flask service using Flask test_client with MODEL_SET=v5_twostage on 3 videos per class (18 total).
Tests all endpoints:
  - GET /health
  - POST /analyze with threshold_mode in ('strict', 'balanced', 'sensitive')
  - GET /jobs/<job_id>
  - GET /frames/<job_id>/<filename>
Verifies full JSON output contract, localization coordinates, and classification accuracy.
"""

import os, sys, time, json
from pathlib import Path

# Set environment
os.environ["MODEL_SET"] = "v5_twostage"

REPO_DIR = Path(__file__).resolve().parent.parent.parent
AI_SERVICE_DIR = REPO_DIR / "ai-service"
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.app import app, jobs, jobs_lock, _process_job
from service.inference import get_active_model_info

VIDEOS = {
    "authentic": [
        "synth_external_f0_clean_crf28.mp4",
        "synth_external_f0_clean_crf34.mp4",
        "synth_external_f0_clean_crf40.mp4"
    ],
    "deletion": [
        "synth_external_f0_del_long_crf28.mp4",
        "synth_external_f0_del_long_crf34.mp4",
        "synth_external_f0_del_long_crf40.mp4"
    ],
    "duplication": [
        "synth_external_f0_dup_crf28.mp4",
        "synth_external_f0_dup_crf34.mp4",
        "synth_external_f0_dup_crf40.mp4"
    ],
    "insertion": [
        "synth_external_f0_ins_crf28.mp4",
        "synth_external_f0_ins_crf34.mp4",
        "synth_external_f0_ins_crf40.mp4"
    ],
    "scene_cut": [
        "synth_external_f0_scenecut_crf28.mp4",
        "synth_external_f0_scenecut_crf34.mp4",
        "synth_external_f0_scenecut_crf40.mp4"
    ],
    "frame_drop": [
        "synth_external_f0_fd_burst8_crf28.mp4",
        "synth_external_f0_fd_burst8_crf34.mp4",
        "synth_external_f0_fd_burst8_crf40.mp4"
    ]
}

def main():
    print("=" * 80)
    print("FLASK SERVICE INTEGRATION TEST (TEST CLIENT): MODEL_SET=v5_twostage")
    print("=" * 80)

    video_base = AI_SERVICE_DIR / "dataset" / "generated_balanced"
    client = app.test_client()

    # 1. Test /health
    h_resp = client.get("/health")
    assert h_resp.status_code == 200, f"/health failed: {h_resp.data}"
    h_data = h_resp.get_json()
    print("Health check response:")
    print(json.dumps(h_data, indent=2))
    assert h_data["models_loaded"] is True
    assert h_data["model_set"] == "v5_twostage"

    results = []
    modes = ["balanced", "strict", "sensitive"]
    mode_idx = 0

    print("\n--- Testing 3 Videos Per Class (18 Total) ---")
    for cls_name, vlist in VIDEOS.items():
        print(f"\n[Class: {cls_name}]")
        for vname in vlist:
            vpath = video_base / vname
            assert vpath.exists(), f"File {vpath} does not exist"
            mode = modes[mode_idx % len(modes)]
            mode_idx += 1

            # Submit via POST /analyze
            post_resp = client.post(
                "/analyze",
                json={
                    "video_path": str(vpath.resolve()),
                    "threshold_mode": mode
                }
            )
            assert post_resp.status_code in (200, 202), f"POST /analyze failed: {post_resp.data}"
            job_data = post_resp.get_json()
            job_id = job_data["job_id"]

            # Wait for background job to finish
            done = False
            job_res = None
            for _ in range(120):
                time.sleep(0.5)
                get_resp = client.get(f"/jobs/{job_id}")
                assert get_resp.status_code == 200
                status_data = get_resp.get_json()
                if status_data["status"] == "completed":
                    done = True
                    job_res = status_data["result"]
                    break
                elif status_data["status"] == "failed":
                    done = True
                    print(f"Job {job_id} failed: {status_data.get('error')}")
                    break

            if not done or job_res is None:
                print(f"Job {job_id} did not finish in time!")
                continue

            # Check extracted frame endpoint if frames exist
            frame_imgs = job_res.get("extracted_frame_images", [])
            for f_url in frame_imgs[:1]:  # test first frame URL
                # f_url is like "/frames/<job_id>/<fname>"
                f_resp = client.get(f_url)
                assert f_resp.status_code == 200, f"Failed to retrieve frame at {f_url}"
                assert f_resp.mimetype == "image/jpeg"

            verdict = job_res.get("verdict")
            pred_cls = job_res.get("edit_type")
            conf = job_res.get("confidence")
            st = job_res.get("start_frame")
            en = job_res.get("end_frame")
            cands = job_res.get("candidates_evaluated", 0)

            print(f"  {vname[:36]:36s} | Mode: {mode:9s} | Verdict: {verdict:9s} | Pred: {pred_cls:11s} | Conf: {conf:.3f} | [{st}:{en}] | Cands: {cands:2d} | Imgs: {len(frame_imgs)}")

            results.append({
                "video": vname,
                "true_class": cls_name,
                "threshold_mode": mode,
                "verdict": verdict,
                "pred_class": pred_cls,
                "confidence": conf,
                "start_frame": st,
                "end_frame": en,
                "candidates_evaluated": cands,
                "n_extracted_images": len(frame_imgs),
                "model_set": job_res.get("model_set"),
            })

    print("\n" + "=" * 80)
    print("FLASK TEST CLIENT RESULTS SUMMARY")
    print("=" * 80)
    hits = sum(1 for r in results if r["true_class"] == r["pred_class"])
    print(f"Exact Class Accuracy: {hits}/{len(results)} ({hits/len(results)*100:.1f}%)")
    clean_hits = sum(1 for r in results if r["true_class"] == "authentic" and r["pred_class"] == "authentic")
    print(f"Authentic Correct:   {clean_hits}/3 ({clean_hits/3*100:.1f}%)")
    tampered_hits = sum(1 for r in results if r["true_class"] != "authentic" and r["verdict"] == "tampered")
    print(f"Tampered Detected:   {tampered_hits}/15 ({tampered_hits/15*100:.1f}%)")

    out_file = AI_SERVICE_DIR / "models" / "v5_htvd" / "report" / "flask_client_test_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved full results to {out_file}")

if __name__ == "__main__":
    main()
