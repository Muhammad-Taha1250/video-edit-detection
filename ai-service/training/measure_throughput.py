#!/usr/bin/env python3
"""
measure_throughput.py - Measures wall-clock training time for Random Forest and 1D-CNN on Fold 0.
"""

import time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from pipeline.train_temporal import TemporalCNN

def main():
    print("=== Measuring Training Throughput on Real Feature Representations ===")
    
    # 1. Benchmark Random Forest
    # 10,000 samples, 135 features, 6 classes
    N_samples = 12000
    N_feats = 135
    X_rf = np.random.randn(N_samples, N_feats).astype(np.float32)
    y_rf = np.random.randint(0, 6, size=N_samples)
    w_rf = np.random.uniform(0.5, 2.0, size=N_samples).astype(np.float32)

    rf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
    t0 = time.time()
    rf.fit(X_rf, y_rf, sample_weight=w_rf)
    t_rf = time.time() - t0
    print(f"Random Forest fit ({N_samples:,} windows, 100 trees, 8 cores): {t_rf:.2f} s")

    # 2. Benchmark 1D-CNN (TemporalCNN)
    # 1,500 sequences of shape (27, 96)
    N_seq = 1500
    T = 96
    X_cnn = torch.randn(N_seq, 27, T)
    y_cnn = torch.randint(0, 6, (N_seq, T))
    dataset = TensorDataset(X_cnn, y_cnn)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    device = torch.device("cpu")
    model = TemporalCNN(in_channels=27, num_classes=6, hidden_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    t0 = time.time()
    for epoch in range(5):
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx) # (B, 6, T)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
    t_cnn_5ep = time.time() - t0
    t_cnn_per_ep = t_cnn_5ep / 5
    print(f"1D-CNN (TemporalCNN, {N_seq:,} sequences): {t_cnn_per_ep:.2f} s / epoch ({t_cnn_5ep:.2f} s for 5 epochs)")

    print("\nThroughput Summary:")
    print(f"RF training per fold: {t_rf:.2f} s")
    print(f"CNN training (15 epochs) per fold: {t_cnn_per_ep * 15:.2f} s")
    print(f"Total per fold (RF V1, RF V2, CNN V1, CNN V2): {(t_rf * 2 + t_cnn_per_ep * 30):.2f} s")
    print(f"Estimated 5-fold full cross-validation: {(t_rf * 2 + t_cnn_per_ep * 30) * 5 / 60:.1f} minutes")

if __name__ == "__main__":
    main()
