import csv
from pathlib import Path

CSV_DIR = Path("/Users/tahasmacbook/fyp_data/external/CSVTED")

csv_files = [
    ("Deletion", CSV_DIR / "Deletion.csv"),
    ("Duplication", CSV_DIR / "Duplication.csv"),
    ("Insertion", CSV_DIR / "Insertion.csv"),
    ("EOP_Deletion", CSV_DIR / "EOP_Deletion.csv"),
    ("EOP_Duplication", CSV_DIR / "EOP_Duplication.csv"),
    ("EOP_Insertion", CSV_DIR / "EOP_Insertion.csv")
]

for set_name, path in csv_files:
    print(f"\n--- {set_name} ---")
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    print(f"Total rows: {len(rows)}")
    
    # Check start..end vs stated count
    mismatches = []
    for idx, r in enumerate(rows):
        vname = r.get("Video_Name", "").strip()
        s_str = r.get("Start of Tamper", "").strip()
        e_str = r.get("End of Tamper", "").strip()
        n_str = r.get("Number of Tampered Frames", "").strip()
        
        try:
            start = int(s_str)
            end = int(e_str)
            stated_n = int(n_str)
            # README: frames are counted from 1 and both ends are included: length = end - start + 1
            calc_n = end - start + 1
            if calc_n != stated_n:
                mismatches.append((vname, start, end, stated_n, calc_n))
        except ValueError as err:
            mismatches.append((vname, s_str, e_str, n_str, f"Parse error: {err}"))
            
    print(f"Internal CSV mismatches (End - Start + 1 != Number of Tampered Frames): {len(mismatches)}")
    for m in mismatches:
        print(f"  Row: {m[0]} | start={m[1]}, end={m[2]} -> stated={m[3]}, calculated={m[4]}")
