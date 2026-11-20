"""
Ingest and analyze src_12.MP4 and clip1_deletion.mp4 for Goal T4 verification.
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Add ai-service to sys.path
_HERE = Path(__file__).resolve().parent
AI_SERVICE = _HERE.parent / "ai-service"
sys.path.insert(0, str(AI_SERVICE))

from service.inference import analyze_video

UPLOADS_DIR = _HERE / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

TEST_SOURCES = [
    {
        "src": Path("/Users/tahasmacbook/fyp_data/test_source_material/src_12.MP4"),
        "filename": "src_12.MP4",
        "requested_by": "Forensic Analyst Jane Doe",
        "case_ref": "CASE-2026-SRC12",
    },
    {
        "src": Path("/Users/tahasmacbook/fyp_data/real_edits_test/clip1_deletion.mp4"),
        "filename": "clip1_deletion.mp4",
        "requested_by": "Forensic Investigator John Smith",
        "case_ref": "CASE-2026-CAD01",
    },
]

def main():
    for item in TEST_SOURCES:
        src_file = item["src"]
        dst_file = UPLOADS_DIR / item["filename"]
        if not dst_file.exists():
            shutil.copy2(src_file, dst_file)
            print(f"Copied {src_file} -> {dst_file}")

        # Compute SHA-256
        with open(dst_file, "rb") as f:
            file_bytes = f.read()
            sha256_hash = hashlib.sha256(file_bytes).hexdigest()

        file_size = len(file_bytes)
        print(f"\nAnalyzing {item['filename']} (size: {file_size}, sha256: {sha256_hash[:12]}...)...")

        # Run analysis
        result = analyze_video(str(dst_file))
        result["sha256"] = sha256_hash
        result["file_size"] = file_size
        result["requested_by"] = item["requested_by"]
        result["case_ref"] = item["case_ref"]
        result["dst_file"] = str(dst_file)

        out_json = _HERE / f"result_{item['filename']}.json"
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved analysis result to {out_json}")


if __name__ == "__main__":
    main()
