"""Summarize R6 before (v5) vs after (v6) on the 31 unique in-scope partner clips.
NOTE: Development evidence only (these partner clips were inspected during development; NOT held-out)."""
import json, csv
from pathlib import Path
import pandas as pd

DIR = Path(__file__).resolve().parent
v5 = json.load(open(DIR / "r6_partner_v5.json"))
v6 = json.load(open(DIR / "r6_partner_v6.json"))

def table(rows, mode):
    sub = [r for r in rows if r["mode"] == mode]
    out = {}
    for cls in ("deletion", "duplication", "insertion"):
        c = [r for r in sub if r["true"] == cls]
        out[cls] = {
            "n": len(c),
            "flagged": sum(1 for r in c if r["verdict"] == "tampered"),
            "type_ok": sum(1 for r in c if r["type_ok"]),
            "type_loc_ok": sum(1 for r in c if r["type_ok"] and r["located"]),
        }
    out["total"] = {
        "n": len(sub),
        "flagged": sum(1 for r in sub if r["verdict"] == "tampered"),
        "type_ok": sum(1 for r in sub if r["type_ok"]),
        "type_loc_ok": sum(1 for r in sub if r["type_ok"] and r["located"]),
    }
    return out

summary = {
    "note": "Development evidence only (NOT held-out); 31 unique in-scope partner clips (20 V4 + 11 real_edits_test).",
    "v5_balanced": table(v5, "balanced"),
    "v6_balanced": table(v6, "balanced"),
    "v5_sensitive": table(v5, "sensitive"),
    "v6_sensitive": table(v6, "sensitive"),
}
json.dump(summary, open(DIR / "r6_summary.json", "w"), indent=1)

# Save full per-clip before/after CSV
m5 = {(r["video"], r["mode"]): r for r in v5}
m6 = {(r["video"], r["mode"]): r for r in v6}
comp = []
for (v, m), r5 in sorted(m5.items()):
    r6 = m6[(v, m)]
    comp.append({
        "video": v, "mode": m, "true": r5["true"],
        "v5_pred": r5["pred"], "v5_span": f"{r5['start']}..{r5['end']}", "v5_ok": int(r5["type_ok"]),
        "v6_pred": r6["pred"], "v6_span": f"{r6['start']}..{r6['end']}", "v6_ok": int(r6["type_ok"]),
        "v6_conf": r6["conf"], "v6_rel": r6["reliability"], "v6_rule": r6["rule"],
    })
pd.DataFrame(comp).to_csv(DIR / "r6_partner_before_after.csv", index=False)

for m in ("balanced", "sensitive"):
    print(f"=== PARTNER 31 CLIPS ({m.upper()}) - DEV EVIDENCE ONLY ===")
    b5, b6 = summary[f"v5_{m}"], summary[f"v6_{m}"]
    for k in ("deletion", "duplication", "insertion", "total"):
        x, y = b5[k], b6[k]
        print(f"  {k:12s} (n={x['n']:2d}): type_ok {x['type_ok']}/{x['n']} -> {y['type_ok']}/{y['n']} | type+loc {x['type_loc_ok']}/{x['n']} -> {y['type_loc_ok']}/{y['n']} | flagged {x['flagged']} -> {y['flagged']}")
print("\nChanged clips at balanced:")
for row in comp:
    if row["mode"] == "balanced" and (row["v5_pred"] != row["v6_pred"] or row["v5_span"] != row["v6_span"]):
        print(" ", row)
