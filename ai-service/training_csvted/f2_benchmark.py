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
from sklearn.metrics import f1_score

torch.set_num_threads(4)

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))
sys.path.insert(0, str(AI_SERVICE / "training_csvted"))

from f2_data import build_datasets, CLASSES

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
        # x: (B, 27, 31)
        h = self.net(x)
        h = h.mean(dim=-1)  # Global average pooling over 31 steps
        return self.head(h)

def main():
    t0 = time.time()
    X_arr, meta_df, _ = build_datasets()
    load_t = time.time() - t0
    print(f"Dataset loaded in {load_t:.2f}s. Total windows (A+B): {len(X_arr)}")

    mask_A = (meta_df["variant"].values == "A")
    df_A = meta_df[mask_A].reset_index(drop=True)
    X_A = X_arr[mask_A]

    # Benchmark Fold 1 training fold
    tr_mask = (df_A["fold"].values != 1)
    X_tr = X_A[tr_mask].reshape(-1, 837)
    y_tr = df_A["label_idx"].values[tr_mask]
    g_tr = df_A["scene"].values[tr_mask]

    inner_cv = StratifiedGroupKFold(n_splits=3)
    inner_splits = list(inner_cv.split(X_tr, y_tr, g_tr))

    # Time 1 RF fit with n_estimators=200 and 1 with 400
    t_rf = time.time()
    for n_est in [200, 400]:
        t1 = time.time()
        rf = RandomForestClassifier(n_estimators=n_est, max_depth=20, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=5)
        tr_i, va_i = inner_splits[0]
        rf.fit(X_tr[tr_i], y_tr[tr_i])
        print(f"  RF single inner fit (n_estimators={n_est}, n={len(tr_i)}): {time.time()-t1:.2f}s")

    # Measure full 8-config x 3-fold inner CV for 1 outer fold
    grid = [
        {"n_estimators": ne, "max_depth": md, "min_samples_leaf": msl}
        for ne in [200, 400]
        for md in [None, 20]
        for msl in [1, 3]
    ]
    t_grid0 = time.time()
    for cfg in grid:
        for tr_i, va_i in inner_splits:
            rf = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **cfg)
            rf.fit(X_tr[tr_i], y_tr[tr_i])
    t_grid_1fold = time.time() - t_grid0
    print(f"Full 8-config x 3-fold inner grid for 1 outer fold: {t_grid_1fold:.2f}s ({t_grid_1fold/60:.2f} min)")

    # Time 1D-CNN 10 epochs on Fold 1
    X_cnn_tr = np.transpose(X_A[tr_mask], (0, 2, 1)) # (N, 27, 31)
    tr_i, va_i = inner_splits[0]
    mean = X_cnn_tr[tr_i].mean(axis=(0, 2), keepdims=True)
    std = X_cnn_tr[tr_i].std(axis=(0, 2), keepdims=True) + 1e-6
    Xt_tr = torch.from_numpy(((X_cnn_tr[tr_i] - mean) / std).astype(np.float32))
    yt_tr = torch.from_numpy(y_tr[tr_i].astype(np.int64))
    dl = DataLoader(TensorDataset(Xt_tr, yt_tr), batch_size=256, shuffle=True)
    model = TempCNN1D()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    t_cnn0 = time.time()
    for ep in range(5):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    t_5ep = time.time() - t_cnn0
    print(f"1D-CNN 5 epochs (n={len(tr_i)}): {t_5ep:.2f}s -> ~25 epochs per fold = {t_5ep*5:.2f}s ({t_5ep*5/60:.2f} min)")

    est_3_rfs_min = (t_grid_1fold * 5 * 3) / 60.0
    est_cnn_min = (t_5ep * 5 * 6) / 60.0 # 5 folds + 1 final
    summary = {
        "grid_1_outer_fold_sec": round(t_grid_1fold, 2),
        "est_3_rf_variants_min": round(est_3_rfs_min, 2),
        "cnn_5ep_sec": round(t_5ep, 2),
        "est_cnn_all_folds_min": round(est_cnn_min, 2),
        "est_total_f2_min": round(est_3_rfs_min + est_cnn_min + 3.0, 2)
    }
    with open(OUT_DIR / "f2_speed_benchmark.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Benchmark summary:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
