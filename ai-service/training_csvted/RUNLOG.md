[2026-11-30 20:27:08] === STARTING D1 FEATURE EXTRACTION PIPELINE UNDER CAFFEINATE ===
[2026-11-30 20:27:08] STAGE 1: Extracting 27 features for Synthetic Dataset v3 (1,000 clips)...
[2026-11-30 20:37:09] Progress Stage 1: 411/1000 clips done (63407 frames, 105.6 FPS, elapsed: 10.0m)
[2026-11-30 20:47:12] Progress Stage 1: 756/1000 clips done (115646 frames, 96.1 FPS, elapsed: 20.1m)
[2026-11-30 20:54:18] STAGE 1 COMPLETE: 1000 synthetic clips cached in 27.16 minutes (93.70 FPS).
[2026-11-30 20:54:18] STAGE 2: Recompressing & extracting real videos interleaved by class (706 instances)...
[2026-12-01 08:15:28] === RESUMING D1 FEATURE EXTRACTION PIPELINE UNDER CAFFEINATE ===
[2026-12-01 08:15:29] STAGE 1 VERIFIED COMPLETE: 1000/1000 clips (cached_skipped=1000, new=0) in 0.8s.
[2026-12-01 08:15:29] STAGE 2: Recompressing & extracting real videos interleaved by class (706 instances)...
[2026-12-01 08:15:29] Stage 2 resume state: 25 already cached, 681 pending.
[2026-12-01 08:17:53] Measured Stage 2 speed on first 25 videos: 74.23 FPS -> Stage 2 remaining est: 54.4 min (Total D1 est: 85.6 min).
[2026-12-01 08:25:36] Progress Stage 2: 130/706 videos done (new=105, 49286 frames, 81.2 FPS, elapsed=10.1m)
[2026-12-01 08:35:47] Progress Stage 2: 215/706 videos done (new=190, 86983 frames, 71.4 FPS, elapsed=20.3m)
[2026-12-01 08:45:57] Progress Stage 2: 352/706 videos done (new=327, 132725 frames, 72.6 FPS, elapsed=30.5m)
[2026-12-01 08:56:00] Progress Stage 2: 508/706 videos done (new=483, 178583 frames, 73.5 FPS, elapsed=40.5m)
[2026-12-01 09:06:02] Progress Stage 2: 670/706 videos done (new=645, 228581 frames, 75.4 FPS, elapsed=50.6m)
[2026-12-01 09:08:49] STAGE 2 COMPLETE: 706/706 real instances cached (681 new, 241481 frames) in 53.34 minutes (75.46 FPS).
[2026-12-01 09:08:49] STAGE 3: Extracting test-only sets (both RAW and CRF 23)...
[2026-12-01 09:08:49] Total test-only items to process: 106
[2026-12-01 09:12:01] STAGE 3 COMPLETE: 106 test items cached (16072 frames) in 3.20 minutes.
[2026-12-01 09:12:01] STAGE 4: Running discriminators and final window counts...
[2026-12-01 09:12:14] === ALL D1 PIPELINE STAGES FINISHED (Resume time: 56.77m, Combined incl Stage 1: 83.93m) ===
[2026-12-01 09:29:21] === F1: GENERATING & CACHING synthetic_dataset_v4_dup (200 clips) ===
[2026-12-01 09:30:55] Prepared 200 synthetic duplication clips across 5 folds.
[2026-12-01 09:31:37] F1 first 20 clips: 41.41s (80.87 FPS) -> Projected total F1 time: 6.90 min [ESTIMATE]
[2026-12-01 09:31:37] F0.5 Top 5 CPU processes during F1 extraction: [{'pid': '1802', 'cpu_pct': 81.2, 'comm': '/Applications/Antigravity IDE.app/Contents/Frameworks/Antigravity IDE Helper (Renderer).app/Contents/MacOS/Antigravity IDE Helper (Renderer)'}, {'pid': '1836', 'cpu_pct': 54.8, 'comm': '/Applications/Antigravity IDE.app/Contents/Frameworks/Antigravity IDE Helper (Plugin).app/Contents/MacOS/Antigravity IDE Helper (Plugin)'}, {'pid': '7165', 'cpu_pct': 53.8, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}, {'pid': '7166', 'cpu_pct': 50.4, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}, {'pid': '7163', 'cpu_pct': 47.7, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}]
[2026-12-01 09:31:37] F0.5 Top 11 CPU processes during F1 extraction: [{'pid': '1802', 'cpu_pct': 81.2, 'comm': '/Applications/Antigravity IDE.app/Contents/Frameworks/Antigravity IDE Helper (Renderer).app/Contents/MacOS/Antigravity IDE Helper (Renderer)'}, {'pid': '1836', 'cpu_pct': 54.8, 'comm': '/Applications/Antigravity IDE.app/Contents/Frameworks/Antigravity IDE Helper (Plugin).app/Contents/MacOS/Antigravity IDE Helper (Plugin)'}, {'pid': '7165', 'cpu_pct': 53.8, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}, {'pid': '7166', 'cpu_pct': 50.4, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}, {'pid': '7163', 'cpu_pct': 47.7, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}, {'pid': '7119', 'cpu_pct': 44.2, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}, {'pid': '7164', 'cpu_pct': 32.6, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}, {'pid': '853', 'cpu_pct': 20.4, 'comm': '/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/158.0.8127.38/Helpers/Google Chrome Helper (Aperitif).app/Contents/MacOS/Google Chrome Helper (Aperitif)'}, {'pid': '164', 'cpu_pct': 17.9, 'comm': '/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer'}, {'pid': '1', 'cpu_pct': 15.7, 'comm': '/sbin/launchd'}, {'pid': '7167', 'cpu_pct': 13.6, 'comm': '/usr/local/Cellar/python@3.11/3.11.18/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python'}]
[2026-12-01 09:38:01] F1 COMPLETE in 8.66 min! Summary: {"duplication": 1291, "interior_ignore": 221, "buffer_ignore": 981, "clean": 1077}
[2026-12-01 09:55:53] === STARTING F2 TRAINING & EVALUATION PIPELINE (80-MIN CAP) ===
[2026-12-01 09:55:55] --- Outer Fold 1/5 ---
[2026-12-01 10:02:13]   Fold 1 chosen config (Variant A inner CV): {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 200} (inner macro_f1=0.4756)
[2026-12-01 10:05:10]   Fold 1 1D-CNN epochs: best=8, ran=15, inner_macro_f1=0.6443
[2026-12-01 10:05:10]   Fold 1 finished in 9.25 min.
[2026-12-01 10:05:10] Measured Fold 1 total time: 9.25 min -> Projected full F2 time: 57.37 min [ESTIMATE] (Cap: 80.0 min)
[2026-12-01 10:05:10] --- Outer Fold 2/5 ---
[2026-12-01 10:05:53] F2 Top 5 CPU processes: 8427(491.6%):Python, 1826(63.6%):Microsoft Edge Helper (Aperitif Renderer), 164(56.3%):WindowServer, 825(41.3%):Microsoft Edge Helper (Aperitif), 480(23.1%):Microsoft Edge
[2026-12-01 10:12:11]   Fold 2 chosen config (Variant A inner CV): {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 200} (inner macro_f1=0.4689)
[2026-12-01 10:15:39]   Fold 2 1D-CNN epochs: best=9, ran=16, inner_macro_f1=0.5903
[2026-12-01 10:15:39]   Fold 2 finished in 10.48 min.
[2026-12-01 10:15:39] --- Outer Fold 3/5 ---
[2026-12-01 10:15:54] F2 Top 5 CPU processes: 8427(496.6%):Python, 461(29.7%):ControlStrip, 386(8.1%):TouchBarServer, 504(1.7%):iTerm2, 855(1.0%):Google Chrome Helper (Aperitif)
[2026-12-01 10:21:45]   Fold 3 chosen config (Variant A inner CV): {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 200} (inner macro_f1=0.4506)
[2026-12-01 10:25:42]   Fold 3 1D-CNN epochs: best=20, ran=27, inner_macro_f1=0.6536
[2026-12-01 10:25:43]   Fold 3 finished in 10.07 min.
[2026-12-01 10:25:43] --- Outer Fold 4/5 ---
[2026-12-01 10:25:54] F2 Top 5 CPU processes: 8427(492.9%):Python, 164(8.5%):WindowServer, 11537(6.9%):Antigravity Helper, 853(6.9%):Google Chrome Helper (Aperitif), 12869(5.9%):Google Chrome Helper (Aperitif Renderer)
[2026-12-01 10:34:14]   Fold 4 chosen config (Variant A inner CV): {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 200} (inner macro_f1=0.4544)
[2026-12-01 10:35:54] F2 Top 5 CPU processes: 8427(451.5%):Python, 122(20.4%):mds, 321(18.4%):mds_stores, 29407(13.7%):sh, 510(5.7%):Terminal
[2026-12-01 10:38:24]   Fold 4 1D-CNN epochs: best=26, ran=33, inner_macro_f1=0.6021
[2026-12-01 10:38:25]   Fold 4 finished in 12.71 min.
[2026-12-01 10:38:25] --- Outer Fold 5/5 ---
[2026-12-01 10:45:54] F2 Top 5 CPU processes: 8427(495.9%):Python, 853(10.7%):Google Chrome Helper (Aperitif), 57357(9.4%):sh, 164(8.6%):WindowServer, 105(5.7%):configd
[2026-12-01 10:46:37]   Fold 5 chosen config (Variant A inner CV): {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 200} (inner macro_f1=0.4597)
[2026-12-01 10:50:19]   Fold 5 1D-CNN epochs: best=24, ran=31, inner_macro_f1=0.576
[2026-12-01 10:50:19]   Fold 5 finished in 11.90 min.
[2026-12-01 10:50:19] --- Training Final All-Folds Models (for Test-Only Evaluation) ---
[2026-12-01 10:55:54] F2 Top 5 CPU processes: 8427(314.6%):Python, 87123(60.6%):clang, 86617(60.3%):clang, 86520(59.8%):clang, 86813(59.7%):clang
[2026-12-01 11:05:57] F2 Top 5 CPU processes: 8427(334.8%):Python, 1732(65.5%):clang, 1248(65.1%):clang, 2039(64.5%):clang, 1927(64.0%):clang
[2026-12-01 11:06:17] Final all-folds chosen config: {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 200} (inner macro_f1=0.4833)
[2026-12-01 11:15:57] F2 Top 5 CPU processes: 14379(89.1%):clang, 14493(88.8%):clang, 14323(88.0%):clang, 14321(87.9%):clang, 14153(87.9%):clang
[2026-12-01 11:24:56] Final 1D-CNN epochs: best=16, ran=23
[2026-12-01 11:24:58] --- Computing CV Metrics, Per-Source Breakdowns, Localisation & Plots ---
[2026-12-01 11:25:15] === F2 CV TRAINING & EVALUATION COMPLETE IN 89.36 MIN ===
[2026-12-03 18:13:59] === STARTING G0 EVALUATION & CNN SQRT RETRAINING (40-MIN CAP) ===
[2026-12-03 18:14:01] --- Fold 1/5 ---
[2026-12-03 18:17:29]   Fold 1 CNN-sqrt epochs: best=10/17, inner_f1=0.6888
[2026-12-03 18:17:58]   Fold 1 finished in 3.95 min.
[2026-12-03 18:17:58] Projected total G0 compute: 22.11 min [ESTIMATE] (Cap: 40.0 min)
[2026-12-03 18:17:58] --- Fold 2/5 ---
[2026-12-03 18:21:19]   Fold 2 CNN-sqrt epochs: best=16/23, inner_f1=0.6406
[2026-12-03 18:22:13]   Fold 2 finished in 4.24 min.
[2026-12-03 18:22:13] --- Fold 3/5 ---
[2026-12-03 18:26:09]   Fold 3 CNN-sqrt epochs: best=26/33, inner_f1=0.6811
[2026-12-03 18:26:49]   Fold 3 finished in 4.61 min.
[2026-12-03 18:26:49] --- Fold 4/5 ---
[2026-12-03 18:30:20]   Fold 4 CNN-sqrt epochs: best=16/23, inner_f1=0.6453
[2026-12-03 18:30:55]   Fold 4 finished in 4.09 min.
[2026-12-03 18:30:55] --- Fold 5/5 ---
[2026-12-03 18:34:09]   Fold 5 CNN-sqrt epochs: best=9/16, inner_f1=0.5746
[2026-12-03 18:34:43]   Fold 5 finished in 3.81 min.
[2026-12-03 18:35:34] --- Evaluating final_real & final_v3 on CV windows & synthetic videos ---
[2026-12-03 18:38:25] --- Computing G0.1 .. G0.7 metrics ---
[2026-12-03 18:44:37] === G0 FAST FINISH: BASELINES + CNN-SQRT + RF-A/B OOF + TEST-ONLY ===
[2026-12-03 18:47:03]   Fold 1 (rf_A, rf_B, cnn_sqrt) done in 2.40m | cnn_sqrt best_ep=10/17
[2026-12-03 18:49:39]   Fold 2 (rf_A, rf_B, cnn_sqrt) done in 2.60m | cnn_sqrt best_ep=16/23
[2026-12-03 18:53:06]   Fold 3 (rf_A, rf_B, cnn_sqrt) done in 3.45m | cnn_sqrt best_ep=26/33
[2026-12-03 18:56:08]   Fold 4 (rf_A, rf_B, cnn_sqrt) done in 3.03m | cnn_sqrt best_ep=16/23
[2026-12-03 18:58:47]   Fold 5 (rf_A, rf_B, cnn_sqrt) done in 2.66m | cnn_sqrt best_ep=9/16
[2026-12-03 18:58:47] --- Evaluating final_real & final_v3 on CV windows & synthetic videos ---
[2026-12-03 19:02:22] === G0 FAST FINISH COMPLETE IN 17.75 MIN ===
[2026-12-06 16:29:03] === I1: REFIT 5 OOF FOLD CNN-SQRT MODELS + SAVE 157 TASK B PREDS + MCNEMAR ===
[2026-12-06 16:29:37]   I1 Fold 1/5 done in 0.54m | best_ep=10/17 inner_f1=0.6888
[2026-12-06 16:31:04]   I1 Fold 2/5 done in 1.45m | best_ep=16/23 inner_f1=0.6406
[2026-12-06 16:32:57]   I1 Fold 3/5 done in 1.88m | best_ep=26/33 inner_f1=0.6811
[2026-12-06 16:34:16]   I1 Fold 4/5 done in 1.32m | best_ep=16/23 inner_f1=0.6453
[2026-12-06 16:35:05]   I1 Fold 5/5 done in 0.82m | best_ep=9/16 inner_f1=0.5746
[2026-12-06 16:35:05] === I1 COMPLETE IN 6.05 MIN ===
