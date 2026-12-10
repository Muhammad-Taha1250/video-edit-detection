import json
import csv
from pathlib import Path
import numpy as np
import cv2

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

# Load inspection info
with open(OUT_DIR / "stricter_duplication_rule_results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

inspections = results["eop_insertion_inspections"]

def get_phash(img_gray):
    # Standard 8x8 DCT pHash on 32x32 resized image
    resized = cv2.resize(img_gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_low = dct[:8, :8]
    med = np.median(dct_low[1:])
    return dct_low > med

def hamming_dist(h1, h2):
    return int(np.count_nonzero(h1 != h2))

rows_images = []
row_labels = []

# Cell dimensions in contact sheet
CELL_W = 200
CELL_H = 120

for idx, item in enumerate(inspections):
    vpath = DATA_ROOT / item["video"]
    s = item["start"]
    e = item["end"]
    sc = item["scene"]
    
    cap = cv2.VideoCapture(str(vpath))
    all_frames = []
    all_hashes = []
    
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        all_frames.append(frame)
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        all_hashes.append(get_phash(g))
        f_idx += 1
    cap.release()
    
    N = len(all_frames)
    # 1-based start s means 0-based index s - 1
    s_idx = s - 1
    
    # Target frames: s-2, s-1, s, s+1, s+2 (0-based: s_idx-2 .. s_idx+2)
    sample_indices = [
        max(0, s_idx - 2),
        max(0, s_idx - 1),
        s_idx,
        min(N - 1, s_idx + 1),
        min(N - 1, s_idx + 2)
    ]
    
    # Find best matching outside frame: at least 16 frames outside [s, e] (1-based), so 0-based outside [s_idx, e_idx]
    e_idx = e - 1
    outside_indices = [i for i in range(N) if i <= (s_idx - 16) or i >= (e_idx + 16)]
    
    target_hash = all_hashes[s_idx]
    target_gray = cv2.cvtColor(all_frames[s_idx], cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    best_out_idx = None
    min_dist = 999999
    best_mad = 999999.0
    
    for oi in outside_indices:
        d = hamming_dist(target_hash, all_hashes[oi])
        ogray = cv2.cvtColor(all_frames[oi], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mad = float(np.mean(np.abs(target_gray - ogray)))
        if d < min_dist or (d == min_dist and mad < best_mad):
            min_dist = d
            best_mad = mad
            best_out_idx = oi
            
    print(f"Video {idx+1}: {item['video']}")
    print(f"  Scene: {sc}, N={N}, s={s}, e={e}")
    print(f"  Best outside frame: {best_out_idx+1} (0-based {best_out_idx}), pHash dist={min_dist}, MAD={best_mad:.2f}")
    
    # Build the 6 frames for this row
    row_cells = []
    col_names = [f"s-2 (f{sample_indices[0]+1})", f"s-1 (f{sample_indices[1]+1})", f"s (f{sample_indices[2]+1}) [CUT]", f"s+1 (f{sample_indices[3]+1})", f"s+2 (f{sample_indices[4]+1})", f"Best Match (f{best_out_idx+1}) [d={min_dist}]"]
    
    indices_to_show = sample_indices + [best_out_idx]
    
    for c_idx, f_i in enumerate(indices_to_show):
        raw_f = all_frames[f_i]
        resized = cv2.resize(raw_f, (CELL_W, CELL_H))
        
        # Add overlay header banner
        header = np.zeros((26, CELL_W, 3), dtype=np.uint8)
        color = (0, 0, 200) if c_idx == 2 else ((0, 180, 0) if c_idx == 5 else (50, 50, 50))
        header[:] = color
        cv2.putText(header, col_names[c_idx], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        
        cell = np.vstack([header, resized])
        row_cells.append(cell)
        
    row_img = np.hstack(row_cells)
    
    # Add title bar on the left for the row
    title_bar = np.zeros((CELL_H + 26, 220, 3), dtype=np.uint8)
    title_bar[:] = (30, 30, 30)
    cv2.putText(title_bar, f"V{idx+1}: {sc[:16]}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(title_bar, f"Ins: [{s}..{e}] (L={e-s+1})", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(title_bar, f"Out f{best_out_idx+1}: pHash={min_dist}b", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 255, 100), 1, cv2.LINE_AA)
    cv2.putText(title_bar, f"Pixel MAD={best_mad:.1f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 255, 100), 1, cv2.LINE_AA)
    
    full_row = np.hstack([title_bar, row_img])
    rows_images.append(full_row)

# Stack all rows into contact sheet
# Top header
TOP_H = 40
sheet_w = rows_images[0].shape[1]
top_header = np.zeros((TOP_H, sheet_w, 3), dtype=np.uint8)
top_header[:] = (20, 20, 20)
cv2.putText(top_header, "EOP Insertion Blocks (5 Inspected Videos): Boundary Transition (s-2..s+2) vs. Best Outside Match", (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

contact_sheet = np.vstack([top_header] + rows_images)
out_png = OUT_DIR / "eop_insertion_contact_sheet.png"
cv2.imwrite(str(out_png), contact_sheet)
print(f"\nContact sheet saved successfully to {out_png} (shape: {contact_sheet.shape})")
