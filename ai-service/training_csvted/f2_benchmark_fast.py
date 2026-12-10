import sys
import time
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

torch.set_num_threads(4)

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))
sys.path.insert(0, str(AI_SERVICE / "training_csvted"))

from f2_data import build_datasets

OUT_DIR = AI_SERVICE / "training_csvted"

class TempCNN1D(nn.Module):
    def __init__(self, in_ch=27, num_classes=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        h = self.net(x).mean(dim=-1)
        return self.head(h)

def main():
    t0 = time.time()
    X_arr, meta_df, _ = build_datasets()
    load_t = time.time() - t0
    print(f"Dataset loaded in {load_t:.2f}s. Windows A={(meta_df['variant']=='A').sum()}, B_only={(meta_df['variant']=='B_only').sum()}", flush=True)

    mask_A = (meta_df["variant"].values == "A")
    df_A = meta_df[mask_A].reset_index(drop=True)
    X_A = X_arr[mask_A]

    tr_mask = (df_A["fold"].values != 1)
    X_tr = X_A[tr_mask].reshape(-1, 837)
    y_tr = df_A["label_idx"].values[tr_mask]
    g_tr = df_A["scene"].values[tr_mask]

    inner_cv = StratifiedGroupKFold(n_splits=3)
    tr_i, va_i = next(inner_cv.split(X_tr, y_tr, g_tr))

    # Measure representative RF fits
    t1 = time.time()
    rf_200 = RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=5)
    rf_200.fit(X_tr[tr_i], y_tr[tr_i])
    t_200 = time.time() - t1
    print(f"RF inner fit (200 trees, depth=None, leaf=1, n={len(tr_i)}): {t_200:.2f}s", flush=True)

    t2 = time.time()
    rf_400 = RandomForestClassifier(n_estimators=400, max_depth=20, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=5)
    rf_400.fit(X_tr[tr_i], y_tr[tr_i])
    t_400 = time.time() - t2
    print(f"RF inner fit (400 trees, depth=20, leaf=3, n={len(tr_i)}): {t_400:.2f}s", flush=True)

    t3 = time.time()
    rf_outer = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=5)
    rf_outer.fit(X_tr, y_tr)
    t_outer_200 = time.time() - t3
    print(f"RF outer fit (200 trees, n={len(X_tr)}): {t_outer_200:.2f}s", flush=True)

    # Measure 1D-CNN 5 epochs
    X_cnn = np.transpose(X_A[tr_mask], (0, 2, 1))
    mean = X_cnn[tr_i].mean(axis=(0, 2), keepdims=True)
    std = X_cnn[tr_i].std(axis=(0, 2), keepdims=True) + 1e-6
    Xt_tr = torch.from_numpy(np.clip((X_cnn[tr_i] - mean) / std, -20, 20).astype(np.float32))
    yt_tr = torch.from_numpy(y_tr[tr_i].astype(np.int64))
    dl = DataLoader(TensorDataset(Xt_tr, yt_tr), batch_size=256, shuffle=True)
    model = TempCNN1D()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    t_c = time.time()
    for _ in range(5):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    t_cnn_5ep = time.time() - t_c
    print(f"1D-CNN 5 epochs (n={len(tr_i)}, torch threads=4): {t_cnn_5ep:.2f}s", flush=True)

    # Projections
    # 1 outer fold of 8-config x 3-fold inner CV = 12 inner fits @200 trees + 12 inner fits @400 trees + 1 outer fit
    est_1_outer_fold_sec = (12 * t_200) + (12 * t_400) + t_outer_200
    est_1_variant_5folds_min = (est_1_outer_fold_sec * 5 + t_outer_200 * 1.2) / 60.0
    est_3_variants_full_grid_min = est_1_variant_5folds_min * 3.0
    # Note: Variant A without self_* has 744 dims vs 837 (sqrt(744)/sqrt(837) = 0.94 -> ~6% faster)
    est_cnn_6fits_min = (t_cnn_5ep * 6 * 6) / 60.0 # ~30 epochs x (5 CV + 1 final)

    res = {
        "n_windows_variant_A": int(len(df_A)),
        "n_windows_variant_B": int(len(X_arr)),
        "rf_inner_200_sec": round(t_200, 2),
        "rf_inner_400_sec": round(t_400, 2),
        "rf_outer_200_sec": round(t_outer_200, 2),
        "cnn_5ep_sec": round(t_cnn_5ep, 2),
        "est_1_outer_fold_full_grid_min": round(est_1_outer_fold_sec / 60.0, 2),
        "est_1_rf_variant_5folds_full_grid_min": round(est_1_variant_5folds_min, 2),
        "est_3_rf_variants_full_grid_min": round(est_3_variants_full_grid_min, 2),
        "est_cnn_6fits_min": round(est_cnn_6fits_min, 2),
        "est_total_f2_full_grid_plus_cnn_min": round(est_3_variants_full_grid_min + est_cnn_6fits_min + 3.0, 2)
    }
    with open(OUT_DIR / "f2_speed_benchmark.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nBENCHMARK PROJECTION:")
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
