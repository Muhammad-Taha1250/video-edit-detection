import csv
from pathlib import Path

CSV_DIR = Path("/Users/tahasmacbook/fyp_data/external/CSVTED")

csv_files = [
    "Deletion.csv",
    "Duplication.csv",
    "Insertion.csv",
    "EOP_Deletion.csv",
    "EOP_Duplication.csv",
    "EOP_Insertion.csv"
]

for name in csv_files:
    p = CSV_DIR / name
    if not p.exists():
        print(f"File {name} NOT FOUND!")
        continue
    with open(p, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        rows = list(reader)
    print(f"\n=======================================================")
    print(f"CSV: {name} (Total rows: {len(rows)})")
    if rows:
        print(f"Header: {rows[0]}")
        print(f"First 3 data rows:")
        for r in rows[1:4]:
            print(f"  {r}")
        print(f"Last data row:")
        print(f"  {rows[-1]}")
