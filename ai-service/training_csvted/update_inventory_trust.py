import csv
import json
from pathlib import Path

CSV_INV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

# Load 24 audit results
with open(OUT_DIR / "duplication_24_audit_results.json", "r", encoding="utf-8") as f:
    audit_24 = {r["path"]: r for r in json.load(f)}

# Read existing inventory
with open(CSV_INV, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = list(reader.fieldnames)
    rows = list(reader)

if "label_trust" not in fieldnames:
    fieldnames.append("label_trust")

trust_counts = {}
for r in rows:
    vname = Path(r["path"]).name
    if vname in audit_24:
        v_info = audit_24[vname]
        v_verdict = v_info["verdict"]
        if v_verdict == "start_and_end_correct_count_wrong":
            r["label_trust"] = "range_verified_count_rounded"
        elif v_verdict == "start_and_count_correct_end_wrong":
            r["label_trust"] = "start_count_verified_end_off_by_1"
        else:
            r["label_trust"] = "range_approximate_off_by_1"
    else:
        r["label_trust"] = "verified_exact"
        
    trust_counts[r["label_trust"]] = trust_counts.get(r["label_trust"], 0) + 1

# Write back updated inventory
with open(CSV_INV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Updated {len(rows)} rows in {CSV_INV} with 'label_trust' column.")
print("Label Trust Breakdown:")
for t, cnt in sorted(trust_counts.items()):
    print(f"  {t}: {cnt}")
