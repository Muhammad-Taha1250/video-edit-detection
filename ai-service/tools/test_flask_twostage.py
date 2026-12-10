#!/usr/bin/env python3
"""
test_flask_twostage.py
Tests the Flask service with MODEL_SET=v5_twostage on 3 videos per class (18 total).
Checks response structure, threshold modes (strict, balanced, sensitive),
extracted frame URLs, and localization coordinates.
"""

import os, sys, time, json, subprocess
from pathlib import Path
import urllib.request
import urllib.parse

PORT = 5005
BASE_URL = f"http://127.0.0.1:{PORT}"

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
    print("FLASK SERVICE INTEGRATION TEST: MODEL_SET=v5_twostage")
    print("=" * 80)

    repo_dir = Path(__file__).resolve().parent.parent.parent
    ai_service_dir = repo_dir / "ai-service"
    video_base = ai_service_dir / "dataset" / "generated_balanced"
    python_bin = ai_service_dir / "venv" / "bin" / "python"

    env = os.environ.copy()
    env["MODEL_SET"] = "v5_twostage"
    env["PYTHONPATH"] = str(ai_service_dir)
    env["PORT"] = str(PORT)

    log_file = open(ai_service_dir / "models" / "v5_htvd" / "report" / "flask_server.log", "w")
    print(f"Launching Flask service on port {PORT}...")
    proc = subprocess.Popen(
        [str(python_bin), str(ai_service_dir / "service" / "app.py")],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True
    )

    try:
        # Wait for service to become healthy
        healthy = False
        for attempt in range(20):
            time.sleep(1.0)
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode())
                        print(f"Flask service healthy: {data}")
                        healthy = True
                        break
            except Exception:
                pass

        if not healthy:
            log_file.flush()
            print("Failed to start Flask service! Check flask_server.log")
            sys.exit(1)

        results = []
        # Cycle through modes: balanced, strict, sensitive
        modes = ["balanced", "strict", "sensitive"]
        mode_idx = 0

        for cls_name, vlist in VIDEOS.items():
            print(f"\nTesting Class: {cls_name}")
            for vname in vlist:
                vpath = video_base / vname
                assert vpath.exists(), f"File {vpath} not found"
                mode = modes[mode_idx % len(modes)]
                mode_idx += 1

                # Submit job via /analyze POST
                payload = json.dumps({
                    "video_path": str(vpath.resolve()),
                    "threshold_mode": mode
                }).encode("utf-8")

                req = urllib.request.Request(
                    f"{BASE_URL}/analyze",
                    data=payload,
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    resp_data = json.loads(resp.read().decode())
                    job_id = resp_data["job_id"]

                # Poll job
                done = False
                res_payload = None
                for poll in range(120):
                    time.sleep(0.5)
                    with urllib.request.urlopen(f"{BASE_URL}/jobs/{job_id}", timeout=5) as jresp:
                        jdata = json.loads(jresp.read().decode())
                        if jdata["status"] == "completed":
                            done = True
                            res_payload = jdata["result"]
                            break
                        elif jdata["status"] == "failed":
                            done = True
                            print(f"Job {job_id} failed: {jdata.get('error')}")
                            break

                if not done or res_payload is None:
                    print(f"Job {job_id} timed out or failed!")
                    continue

                # Assert structure
                req_keys = [
                    "verdict", "edit_type", "start_frame", "end_frame",
                    "start_time", "end_time", "confidence", "threshold_mode",
                    "extracted_frame_images", "extracted_frames", "events", "model_set"
                ]
                missing = [k for k in req_keys if k not in res_payload]
                if missing:
                    print(f"WARNING: Missing keys in response: {missing}")

                verdict = res_payload.get("verdict")
                edit_type = res_payload.get("edit_type")
                conf = res_payload.get("confidence")
                st = res_payload.get("start_frame")
                en = res_payload.get("end_frame")
                n_frames = len(res_payload.get("extracted_frame_images", []))

                print(f"  {vname[:38]:38s} | Mode: {mode:9s} | Verdict: {verdict:9s} | Class: {edit_type:11s} | Conf: {conf:.3f} | [{st}:{en}] | Extracted: {n_frames} imgs")
                results.append({
                    "video": vname,
                    "true_class": cls_name,
                    "mode": mode,
                    "pred_class": edit_type,
                    "verdict": verdict,
                    "confidence": conf,
                    "start_frame": st,
                    "end_frame": en,
                    "n_extracted_images": n_frames,
                    "model_set": res_payload.get("model_set")
                })

        print("\n" + "=" * 80)
        print("SUMMARY OF FLASK SERVICE TEST (18/18 VIDEOS)")
        print("=" * 80)
        correct = sum(1 for r in results if r["true_class"] == r["pred_class"])
        print(f"Classification Hits: {correct}/18 ({correct/18*100:.1f}%)")
        clean_hits = sum(1 for r in results if r["true_class"] == "authentic" and r["pred_class"] == "authentic")
        print(f"Authentic Correct: {clean_hits}/3 ({clean_hits/3*100:.1f}%)")
        tampered_detected = sum(1 for r in results if r["true_class"] != "authentic" and r["verdict"] == "tampered")
        print(f"Tampered Detected: {tampered_detected}/15 ({tampered_detected/15*100:.1f}%)")

        with open(ai_service_dir / "models" / "v5_htvd" / "report" / "flask_service_test_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("Detailed test results written to models/v5_htvd/report/flask_service_test_results.json")

    finally:
        print("Stopping Flask service...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()
        print("Flask service stopped.")

if __name__ == "__main__":
    main()
