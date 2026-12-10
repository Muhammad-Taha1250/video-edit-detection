import sys
import json
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
import pandas as pd
import torch

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))
sys.path.insert(0, str(AI_SERVICE / "training_csvted"))

from pipeline.features_v2 import FEATURE_NAMES_V2
from f2_data import build_datasets, CLASSES, CLASS_TO_IDX, N_PAIRS, STRIDE, T
from f2_eval_utils import merge_consecutive_windows_to_spans
from run_f2_training import TempCNN1D, predict_cnn_probs

MODELS_OUT = AI_SERVICE / "models" / "v5_csvted"
REPORT_DIR = MODELS_OUT / "report"

def main():
    X_arr, meta_df, video_records = build_datasets()
    rf_A = joblib.load(MODELS_OUT / "rf_variant_a.joblib")
    rf_B = joblib.load(MODELS_OUT / "rf_variant_b.joblib")
    cnn_meta = json.load(open(MODELS_OUT / "cnn_variant_a_meta.json"))
    cmean = np.array(cnn_meta["mean"], dtype=np.float32)
    cstd = np.array(cnn_meta["std"], dtype=np.float32)
    cnn_A = TempCNN1D(in_ch=27, num_classes=len(CLASSES))
    cnn_A.load_state_dict(torch.load(MODELS_OUT / "cnn_variant_a.pt", map_location="cpu"))
    cnn_A.eval()

    # 1. Hypothesis H1: Why does 1D-CNN have 41.72% FAR on VIFFD clean vs 23.13% on CSVTED clean?
    # Inspect predictions on VIFFD clean real videos
    viffd_recs = [r for r in video_records if r["source_domain"] == "real_viffd"][:5]
    csvted_clean_recs = [r for r in video_records if r["source_domain"] == "real_csvted" and r["true_class"] == "deletion"][:3]

    idx_mad = FEATURE_NAMES_V2.index("pixel_mad")
    idx_flow = FEATURE_NAMES_V2.index("flow_mag")
    idx_edge = FEATURE_NAMES_V2.index("edge_diff")

    fa_class_dist_viffd = Counter()
    fa_class_dist_csvted = Counter()
    viffd_examples = []
    for rec in [r for r in video_records if r["source_domain"] == "real_viffd"]:
        feats = rec["feats"]
        wins = [feats[k*STRIDE : k*STRIDE+N_PAIRS] for k in range((len(feats)-N_PAIRS)//STRIDE + 1)]
        if not wins: continue
        Xw = np.array(wins, dtype=np.float32)
        pCNN = predict_cnn_probs(cnn_A, Xw, cmean, cstd)
        yCNN = np.argmax(pCNN, axis=1)
        for c in yCNN:
            if c != 0:
                fa_class_dist_viffd[CLASSES[c]] += 1
        if len(viffd_examples) < 3:
            viffd_examples.append({
                "video": rec["video_id"],
                "n_win": len(wins),
                "mean_pixel_mad": round(float(np.mean(feats[:, idx_mad])), 2),
                "mean_flow_mag": round(float(np.mean(feats[:, idx_flow])), 2),
                "cnn_pred_counts": dict(Counter(CLASSES[c] for c in yCNN)),
                "rf_B_pred_counts": dict(Counter(CLASSES[c] for c in rf_B.predict(Xw.reshape(-1, 837))))
            })

    # Also check CSVTED clean windows FA class breakdown from df_A
    df_A = meta_df[meta_df["variant"] == "A"].reset_index(drop=True)
    X_A_seq = X_arr[meta_df["variant"].values == "A"]
    # Use saved confusion matrices for CSVTED/VIFFD
    cm_cnn_viffd = pd.read_csv(REPORT_DIR / "cnn_variant_a_viffd_confusion_matrix.csv", index_col=0)
    cm_cnn_csvted = pd.read_csv(REPORT_DIR / "cnn_variant_a_csvted_confusion_matrix.csv", index_col=0)

    # 2. Hypothesis H2: Why did RF A & B miss 100% of real CSVTED insertion windows (0% recall) while scoring 76% on synth insertion?
    real_ins_recs = [r for r in video_records if r["source_domain"] == "real_csvted" and r["true_class"] == "insertion" and r["is_unique_eval"]][:4]
    synth_ins_recs = [r for r in video_records if r["source_domain"] == "synth_v3" and r["true_class"] == "insertion"][:4]

    ins_diag = {"real_examples": [], "synth_examples": []}
    for label, lst in [("real_examples", real_ins_recs), ("synth_examples", synth_ins_recs)]:
        for rec in lst:
            feats = rec["feats"]
            fps = rec["fps"]
            wins = [feats[k*STRIDE : k*STRIDE+N_PAIRS] for k in range((len(feats)-N_PAIRS)//STRIDE + 1)]
            if not wins: continue
            Xw = np.array(wins, dtype=np.float32)
            pA = rf_A.predict_proba(Xw.reshape(-1, 837))
            yA = np.argmax(pA, axis=1)
            # Check pixel_mad at true junctions
            j_frames = [int(round(t * fps)) for t in rec["gt_juncs_s"]]
            j_mads = [round(float(feats[min(len(feats)-1, max(0, jf-1)), idx_mad]), 2) for jf in j_frames]
            j_edges = [round(float(feats[min(len(feats)-1, max(0, jf-1)), idx_edge]), 2) for jf in j_frames]
            ins_diag[label].append({
                "video": rec["video_id"],
                "n_frames": rec["n_frames"],
                "junc_frames": j_frames,
                "junc_pixel_mad": j_mads,
                "junc_edge_diff": j_edges,
                "median_bg_mad": round(float(np.median(feats[:, idx_mad])), 2),
                "rf_A_pred_counts": dict(Counter(CLASSES[c] for c in yA)),
                "rf_A_max_ins_prob": round(float(np.max(pA[:, CLASS_TO_IDX["insertion"]])), 3)
            })

    # 3. Hypothesis H3: Verify why junction edge hit (<=0.30s) is ~10-19% while midpoint/contains hit is 40-81%
    loc_examples = []
    for cls_tgt in ["deletion", "insertion", "scene_cut"]:
        rec = next(r for r in video_records if r["is_unique_eval"] and r["true_class"] == cls_tgt)
        feats = rec["feats"]
        fps = rec["fps"]
        wins = [feats[k*STRIDE : k*STRIDE+N_PAIRS] for k in range((len(feats)-N_PAIRS)//STRIDE + 1)]
        Xw = np.array(wins, dtype=np.float32)
        yCNN = np.argmax(predict_cnn_probs(cnn_A, Xw, cmean, cstd), axis=1)
        spans = merge_consecutive_windows_to_spans(yCNN, fps)
        loc_examples.append({
            "video": rec["video_id"],
            "true_class": cls_tgt,
            "fps": fps,
            "gt_juncs_s": [round(x, 3) for x in rec["gt_juncs_s"]],
            "predicted_spans": [
                {"cls": sp["class"], "start_s": round(sp["start_s"], 3), "end_s": round(sp["end_s"], 3), "mid_s": round(sp["mid_s"], 3)}
                for sp in spans
            ]
        })

    out = {
        "h1_viffd_examples": viffd_examples,
        "h1_viffd_original_pred_row": cm_cnn_viffd.loc["original"].to_dict(),
        "h1_csvted_original_pred_row": cm_cnn_csvted.loc["original"].to_dict(),
        "h2_real_vs_synth_insertion": ins_diag,
        "h3_localisation_examples": loc_examples
    }
    with open(REPORT_DIR / "failure_verification_examples.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
