#!/usr/bin/env python3
"""
print_true_table.py - Generates the True Table (Condition 1):
Classes x {real HTVD files, synthetic from HTVD masters, synthetic from external}
with video and window counts, per fold.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"

def compute_windows(total_frames: int, window_size: int = 16, step: int = 4) -> int:
    pairs = max(0, total_frames - 1)
    if pairs < window_size:
        return 1 if pairs > 0 else 0
    return int((pairs - window_size) // step) + 1

def main():
    df = pd.read_csv(MANIFEST_PATH)
    df["windows"] = df["total_frames"].apply(compute_windows)

    # Map domain to the 3 origins requested:
    # {real HTVD files, synthetic from HTVD masters, synthetic from external}
    origin_map = {
        "htvd_disk": "Real HTVD",
        "htvd_master": "Synth HTVD-Master",
        "external": "Synth External"
    }
    df["origin"] = df["domain"].map(origin_map)

    print("=" * 80)
    print("TRUE TABLE (Condition 1): Videos and Window Counts per Class x Origin")
    print("=" * 80)

    # 1. Overall Table
    summary_vid = pd.crosstab(df["edit_type"], df["origin"], margins=True)
    summary_win = pd.crosstab(df["edit_type"], df["origin"], values=df["windows"], aggfunc="sum", margins=True).fillna(0).astype(int)

    # Combined Table: "Videos (Windows)"
    combined = pd.DataFrame(index=summary_vid.index)
    for col in summary_vid.columns:
        combined[col] = [f"{v} ({w:,})" for v, w in zip(summary_vid[col], summary_win[col])]

    print("\n--- OVERALL DATASET: Videos (Windows) ---")
    print(combined.to_string())

    # 2. Per-Fold Tables
    for f in range(5):
        df_f = df[df["fold"] == f]
        vid_f = pd.crosstab(df_f["edit_type"], df_f["origin"], margins=True)
        win_f = pd.crosstab(df_f["edit_type"], df_f["origin"], values=df_f["windows"], aggfunc="sum", margins=True).fillna(0).astype(int)
        
        comb_f = pd.DataFrame(index=vid_f.index)
        for col in vid_f.columns:
            comb_f[col] = [f"{v} ({w:,})" for v, w in zip(vid_f[col], win_f[col])]

        print(f"\n--- FOLD {f}: Videos (Windows) ---")
        print(comb_f.to_string())

    return combined

if __name__ == "__main__":
    main()
