#!/usr/bin/env python3
"""
generate_htvd_inventory.py - Produces htvd_inventory.csv for HTVD dataset.
Columns: path, folder, duration, fps, resolution, codec, frames, tamper_type, original_id, source_id
"""

import os
import sys
import re
import csv
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2

DRIVE_DIR = Path(os.path.expanduser("~/fyp_data/external/drive_set"))
XLSX_PATH = DRIVE_DIR / "HTVD Tampered Dataset Description.xlsx"
OUT_CSV = DRIVE_DIR / "htvd_inventory.csv"
WORKSPACE_CSV = Path(__file__).resolve().parent.parent / "dataset" / "htvd_inventory.csv"


def parse_recompressed_map(xlsx_path):
    with zipfile.ZipFile(xlsx_path, "r") as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_tree = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in ss_tree.findall("main:si", ns):
                t = si.find("main:t", ns)
                if t is not None and t.text:
                    strings.append(t.text)
                else:
                    parts = [r.text for r in si.findall(".//main:t", ns) if r.text]
                    strings.append("".join(parts))

        wb_tree = ET.fromstring(z.read("xl/workbook.xml"))
        wb_rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in wb_rels}
        ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sheet_info = {
            s.attrib["name"]: "xl/" + rel_map[s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
            for s in wb_tree.findall("main:sheets/main:sheet", ns)
        }

        s_tree = ET.fromstring(z.read(sheet_info["Recompressed"]))
        recomp_rows = []
        for r in s_tree.findall(".//main:row", ns):
            row_cells = []
            for c in r.findall("main:c", ns):
                c_type = c.attrib.get("t")
                val_el = c.find("main:v", ns)
                if val_el is not None and val_el.text:
                    val = val_el.text
                    if c_type == "s":
                        val = strings[int(val)] if int(val) < len(strings) else val
                    row_cells.append(val)
                else:
                    row_cells.append("")
            if any(row_cells):
                recomp_rows.append(row_cells)

    recomp_map = {}
    for r in recomp_rows[1:]:
        vid_name = r[0]
        orig_name = r[1]
        idx = int(vid_name.replace("R", ""))
        recomp_map[idx] = orig_name
    return recomp_map


def main():
    if not DRIVE_DIR.exists():
        print(f"Error: {DRIVE_DIR} does not exist.")
        sys.exit(1)

    print(f"Reading labels from {XLSX_PATH}...")
    recomp_map = parse_recompressed_map(XLSX_PATH)
    name_to_id = {v.lower(): k for k, v in recomp_map.items()}

    rows = []
    pat = re.compile(r"^([A-Za-z_]+?)(\d+)_(?:(h264)_)?(\d+)_([A-Za-z]+)_(\d+)\.mp4$")

    # 1. Walk authentic/
    p_auth = DRIVE_DIR / "authentic" / "Authentic"
    if p_auth.exists():
        print("Scanning authentic/Authentic/...")
        for f in sorted(os.listdir(p_auth)):
            if not f.endswith(".mp4"):
                continue
            fp = p_auth / f
            m = pat.match(f)
            vid_id = int(m.group(2)) if m else None
            orig_name = recomp_map.get(vid_id, "unknown")
            source_id = vid_id

            cap = cv2.VideoCapture(str(fp))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip() or "h264"
            cap.release()

            duration = round(frames / fps, 3) if fps > 0 else 0.0

            rows.append({
                "path": str(fp),
                "folder": "authentic",
                "duration": duration,
                "fps": round(fps, 2),
                "resolution": f"{w}x{h}",
                "codec": "h264",
                "frames": frames,
                "tamper_type": "authentic",
                "original_id": orig_name,
                "source_id": source_id,
            })

    # 2. Walk interframe/
    p_inter = DRIVE_DIR / "interframe" / "Interframe"
    if p_inter.exists():
        print("Scanning interframe/Interframe/...")
        for root, dirs, files in os.walk(p_inter):
            for f in sorted(files):
                if not f.endswith(".mp4"):
                    continue
                fp = Path(root) / f
                rel_dir = os.path.relpath(root, p_inter)
                m = pat.match(f)
                vid_id = int(m.group(2)) if m else None
                orig_name = recomp_map.get(vid_id, "unknown")
                source_id = vid_id

                # determine tamper type from folder/name
                rel_lower = rel_dir.lower()
                f_lower = f.lower()
                if "authentic" in rel_lower or "auth" in f_lower:
                    tamper_type = "authentic_host"
                elif "duplication" in rel_lower or "stfdup" in f_lower:
                    tamper_type = "duplication"
                elif "deletion" in rel_lower or ("stfd" in f_lower and "stfdup" not in f_lower):
                    tamper_type = "deletion"
                elif "insertion" in rel_lower or "stfi" in f_lower:
                    tamper_type = "insertion"
                else:
                    tamper_type = "interframe_unknown"

                cap = cv2.VideoCapture(str(fp))
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

                duration = round(frames / fps, 3) if fps > 0 else 0.0

                rows.append({
                    "path": str(fp),
                    "folder": f"interframe/{rel_dir}",
                    "duration": duration,
                    "fps": round(fps, 2),
                    "resolution": f"{w}x{h}",
                    "codec": "h264",
                    "frames": frames,
                    "tamper_type": tamper_type,
                    "original_id": orig_name,
                    "source_id": source_id,
                })

    # 3. Walk original/
    p_orig = DRIVE_DIR / "original" / "original"
    if p_orig.exists():
        print("Scanning original/original/...")
        for f in sorted(os.listdir(p_orig)):
            if not (f.endswith(".MOV") or f.endswith(".mov") or f.endswith(".mp4")):
                continue
            fp = p_orig / f
            base = os.path.splitext(f)[0]
            source_id = name_to_id.get(base.lower(), base)

            cap = cv2.VideoCapture(str(fp))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            duration = round(frames / fps, 3) if fps > 0 else 0.0

            rows.append({
                "path": str(fp),
                "folder": "original",
                "duration": duration,
                "fps": round(fps, 2),
                "resolution": f"{w}x{h}",
                "codec": "prores_or_h264",
                "frames": frames,
                "tamper_type": "original",
                "original_id": base,
                "source_id": source_id,
            })

    # Write CSV
    fieldnames = [
        "path",
        "folder",
        "duration",
        "fps",
        "resolution",
        "codec",
        "frames",
        "tamper_type",
        "original_id",
        "source_id",
    ]

    print(f"\nWriting {len(rows)} records to {OUT_CSV} and {WORKSPACE_CSV}...")
    for out_p in [OUT_CSV, WORKSPACE_CSV]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", newline="") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"Done! Successfully wrote {len(rows)} rows.")


if __name__ == "__main__":
    main()
