"""R3 acceptance run (layered on R1). Rule parameters fixed before the OOF run:
  lagged-similar run := consecutive rows with min_dist <= 0.4*median(pHash) [video background], lag in [16,150],
  lag within +/-2 of the run's running median; run length >= 24 rows -> emit duplication [first_row, last_row]."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from pipeline.decision_v6 import dup_run

OUT = Path(__file__).resolve().parent
cv = load_cached_videos()
r1 = pd.read_csv(OUT / "oof_r1_balanced.csv")
rows, fired = [], []
for _, r in r1.iterrows():
    feats = cv[r.video][1]
    run = dup_run(feats)
    pred = r.pred_class
    if run is not None:
        pred = "duplication"
        fired.append(dict(video=r.video, true=r.true_class, start=run[0], end=run[1], r1_pred=r.pred_class))
    rows.append(dict(true_class=r.true_class, pred_class=pred))
base = summarize(r1.to_dict("records")); new = summarize(rows)
fd = pd.DataFrame(fired)
out = dict(r1=base, r1_r3=new, fired_by_true_class=fd.true.value_counts().to_dict() if len(fd) else {}, n_fired=len(fd))
json.dump(out, open(OUT / "r3_results.json", "w"), indent=1)
fd.to_csv(OUT / "r3_fired.csv", index=False)
for k in ("r1", "r1_r3"):
    b = out[k]
    print(k, "cleanFA", b["clean_fa"], b["clean_fa_pct"], "flag%", b["tampered_flagged_pct"], {c: (b[c]["ok"], b[c]["n"], b[c]["pct"]) for c in EVAL_CLASSES})
print("fired", out["n_fired"], out["fired_by_true_class"])
