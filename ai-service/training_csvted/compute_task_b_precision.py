import json
import numpy as np
from pathlib import Path

RESULTS_JSON = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/task_b_baseline_results.json")

with open(RESULTS_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

vids = data["sample_video_predictions"]

def compute_model_precision(model_key):
    tot_events = 0
    aligned_events = 0
    events_per_vid = []
    
    for v in vids:
        gt_juncs = v["gt_junc_times"]
        m_res = v[model_key]
        evs = m_res["events"]
        n_ev = len(evs)
        events_per_vid.append(n_ev)
        tot_events += n_ev
        
        for e in evs:
            st = e.get("start_time", 0.0)
            et = e.get("end_time", 0.0)
            
            # Check if this event is within 0.30s of any true junction
            is_aligned = False
            for gt_t in gt_juncs:
                if abs(st - gt_t) <= 0.30 or abs(et - gt_t) <= 0.30:
                    is_aligned = True
                    break
            if is_aligned:
                aligned_events += 1
                
    precision = (aligned_events / tot_events * 100.0) if tot_events > 0 else 0.0
    med_events = float(np.median(events_per_vid))
    max_events = int(np.max(events_per_vid))
    
    return {
        "total_events": tot_events,
        "aligned_events": aligned_events,
        "event_precision_pct": round(precision, 2),
        "median_events_per_video": med_events,
        "max_events_per_video": max_events
    }

prec_real = compute_model_precision("final_real")
prec_v3 = compute_model_precision("final_v3")

output = {
    "final_real": prec_real,
    "final_v3": prec_v3
}

print("\n==================== TASK B EVENT METRICS & PRECISION ====================")
for m_name, res in [("MODEL: final_real", prec_real), ("MODEL: final_v3", prec_v3)]:
    print(f"\n--- {m_name} ---")
    print(f"Total events emitted:     {res['total_events']}")
    print(f"Aligned events (<=0.30s): {res['aligned_events']}")
    print(f"Event Precision:          {res['event_precision_pct']:.2f}% ({res['aligned_events']}/{res['total_events']})")
    print(f"Events per video (Median): {res['median_events_per_video']}")
    print(f"Events per video (Max):    {res['max_events_per_video']}")

with open(RESULTS_JSON.parent / "task_b_event_precision.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)
