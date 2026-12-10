#!/usr/bin/env python3
"""
check_ground_truth_20.py - Verifies stated edit frame vs actual frame-difference peak on 24 videos.
"""

import os
import re
import random
import glob
import zipfile
import xml.etree.ElementTree as ET
import cv2
import numpy as np

DRIVE_DIR = "/Users/tahasmacbook/fyp_data/external/drive_set"
XLSX_PATH = os.path.join(DRIVE_DIR, "HTVD Tampered Dataset Description.xlsx")

def load_edit_positions():
    with zipfile.ZipFile(XLSX_PATH, "r") as z:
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
        sheet_info = {s.attrib["name"]: "xl/" + rel_map[s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]] for s in wb_tree.findall("main:sheets/main:sheet", ns)}

        edit_positions = {}
        for s_name in ["delete25", "delete50", "delete100", "duplication25", "duplication50", "duplication100", "insert25", "insert50", "insert100"]:
            m = re.match(r"([a-z]+)(\d+)", s_name)
            etype, elen = m.groups()
            s_tree = ET.fromstring(z.read(sheet_info[s_name]))
            for r in s_tree.findall(".//main:row", ns):
                cells = []
                for c in r.findall("main:c", ns):
                    c_type = c.attrib.get("t")
                    val_el = c.find("main:v", ns)
                    if val_el is not None and val_el.text:
                        val = val_el.text
                        if c_type == "s":
                            val = strings[int(val)] if int(val) < len(strings) else val
                        cells.append(val)
                if len(cells) >= 2:
                    id_m = re.search(r"(\d+)", cells[0])
                    if id_m:
                        vid_id = int(id_m.group(1))
                        try:
                            pos = float(cells[1])
                            edit_positions[(etype, int(elen), vid_id)] = pos
                        except ValueError:
                            pass
        return edit_positions

def main():
    edit_pos = load_edit_positions()
    print(f"Loaded {len(edit_pos)} stated edit positions.")

    pat = re.compile(r"^([A-Za-z_]+?)(\d+)_(?:(h264)_)?(\d+)_([A-Za-z]+)_(\d+)\.mp4$")

    test_candidates = {"deletion": [], "duplication": [], "insertion": []}

    # Deletions
    for f in glob.glob(os.path.join(DRIVE_DIR, "interframe", "Interframe", "SmartDeletion", "*", "*.mp4")):
        m = pat.match(os.path.basename(f))
        folder = os.path.basename(os.path.dirname(f))
        len_m = re.search(r"(\d+)", folder)
        if m and len_m:
            vid_id = int(m.group(2))
            elen = int(len_m.group(1))
            if ("delete", elen, vid_id) in edit_pos:
                test_candidates["deletion"].append((elen, vid_id, edit_pos[("delete", elen, vid_id)], f))

    # Duplications
    for f in glob.glob(os.path.join(DRIVE_DIR, "interframe", "Interframe", "SmartDuplication", "*", "*.mp4")):
        m = pat.match(os.path.basename(f))
        folder = os.path.basename(os.path.dirname(f))
        len_m = re.search(r"(\d+)", folder)
        if m and len_m:
            vid_id = int(m.group(2))
            elen = int(len_m.group(1))
            if ("duplication", elen, vid_id) in edit_pos:
                test_candidates["duplication"].append((elen, vid_id, edit_pos[("duplication", elen, vid_id)], f))

    # Insertions
    for f in glob.glob(os.path.join(DRIVE_DIR, "interframe", "Interframe", "SmartInsertion", "SmartInsertion*", "*.mp4")):
        m = pat.match(os.path.basename(f))
        folder = os.path.basename(os.path.dirname(f))
        len_m = re.search(r"(\d+)", folder)
        if m and len_m:
            vid_id = int(m.group(2))
            elen = int(len_m.group(1))
            if ("insert", elen, vid_id) in edit_pos:
                test_candidates["insertion"].append((elen, vid_id, edit_pos[("insert", elen, vid_id)], f))

    random.seed(42)
    selected = []
    for t in ["deletion", "duplication", "insertion"]:
        pool = test_candidates[t]
        random.shuffle(pool)
        for elen, vid_id, pos, fpath in pool[:8]:
            selected.append((t, elen, vid_id, pos, fpath))

    print(f"\nEvaluating {len(selected)} videos:")
    header = f"{'Type':12s} | {'File':28s} | {'Len':4s} | {'Stated Frame':12s} | {'Peak Frame':10s} | {'Delta':6s} | {'Peak MAD':8s} | {'Mean MAD':8s}"
    print(header)
    print("-" * len(header))

    deltas = []
    for etype, elen, vid_id, stated_f, fpath in selected:
        fname = os.path.basename(fpath)
        cap = cv2.VideoCapture(fpath)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret: break
            # small resize for speed
            small = cv2.resize(frame, (160, 90))
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        cap.release()

        diffs = [float(np.mean(np.abs(frames[i].astype(float) - frames[i-1].astype(float)))) for i in range(1, len(frames))]
        if not diffs:
            continue

        # In deletion and insertion, a cut boundary produces a sharp jump in diffs.
        # In duplication, the boundary is where duplication begins or ends (diffs drop to ~0 during duplicated frames if exact clone, or discontinuity at boundary).
        # Let's inspect peak difference
        peak_idx_1based = int(np.argmax(diffs)) + 1
        peak_val = diffs[peak_idx_1based - 1]
        mean_val = float(np.mean(diffs))
        delta = peak_idx_1based - int(stated_f)

        # For duplication, check if diffs near stated_f drop to 0
        dup_zero_range = None
        if etype == "duplication":
            # check if there is a flat zero difference range
            zero_diffs = [i+1 for i, d in enumerate(diffs) if d < 0.1]
            if zero_diffs:
                dup_zero_range = (min(zero_diffs), max(zero_diffs))

        deltas.append((etype, delta))
        print(f"{etype:12s} | {fname:28s} | {elen:<4d} | {stated_f:<12.1f} | {peak_idx_1based:<10d} | {delta:<6d} | {peak_val:<8.2f} | {mean_val:<8.2f}")

    print("\nSummary of deltas (Peak Frame - Stated Frame):")
    del_deltas = [d for t, d in deltas if t == "deletion"]
    ins_deltas = [d for t, d in deltas if t == "insertion"]
    print(f"Deletion peak deltas: {del_deltas}")
    print(f"Insertion peak deltas: {ins_deltas}")

if __name__ == "__main__":
    main()
