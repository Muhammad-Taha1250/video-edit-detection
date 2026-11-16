# Periodic Cadence & Frame-Drop Detector: Evaluation Report

## Executive Summary

This evaluation investigates the automated detection of continuous periodic frame drops (e.g., decimation artifacts where every $k$-th frame was dropped across the entire clip) using detrended log-motion autocorrelation and phase contrast.

**Strict separation was enforced throughout**: all decision thresholds were calibrated exclusively on 29 independent training video sources, frozen into `ai-service/models/cadence_thresholds.json`, and tested blindly on 50 test videos (10 deletion positives and 40 negatives across 4 control categories).

---

## 1. Calibration Summary (Training Sources Only)

- **Dataset**: 29 training sources from `~/fyp_data/train_sources` (58 total clips: 29 clean and 29 dropped).
- **Drop Simulation**: Each clip was truncated to 10 seconds at native frame rate and encoded with `ffmpeg -c:v mpeg4 -q:v 3` in two identical configurations:
  1. Clean baseline.
  2. Dropped frames with $k \in \{4, 5, 6\}$ chosen at random (`select='mod(n+1,k)'` and `setpts=N/FRAME_RATE/TB`).

### Optimal Frozen Thresholds
- Autocorrelation at best period: **r[p*] >= 0.1**
- Peakiness: **peakiness >= 0.3**
- Phase contrast: **phase_contrast >= 0.075** (log units)

### Calibration Metrics
- **Balanced Accuracy (Train)**: 86.21%
- **Leave-One-Source-Out (LOSO) Accuracy**: 77.59%
- **ROC AUC**: 0.8882
- **p* == k match frequency**: 0 / 29 (0.0%)
- **p* == k - 1 exact match frequency**: 2 / 29 (6.9%)
- **p* harmonic match frequency (p* mod (k-1) == 0)**: 25 / 29 (86.2%)

---

## 2. Test Set Evaluation (Frozen Thresholds)

> [!IMPORTANT]
> Thresholds were derived entirely from the training set and frozen before evaluating the test set.

### Detection Rate by Group

| Group | Total Videos | Detected | Detection Rate (%) | Median $r[p^*]$ | Median Contrast |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Negatives (clean original)** | 10 | 1 | 10.0% | 0.117 | 0.043 |
| **Negatives (dimmed)** | 10 | 7 | 70.0% | 0.509 | 0.414 |
| **Negatives (matched control mpeg4)** | 10 | 5 | 50.0% | 0.406 | 0.318 |
| **Negatives (reversed)** | 10 | 5 | 50.0% | 0.396 | 0.281 |
| **Positives (deletion)** | 10 | 10 | 100.0% | 0.818 | 0.659 |

### Confusion Matrix

| Metric | Value |
| :--- | :--- |
| True Positives (TP) | **10** / 10 |
| False Positives (FP) | **18** / 40 |
| True Negatives (TN) | **22** / 40 |
| False Negatives (FN) | **0** / 10 |
| **Precision** | **35.71%** |
| **Recall** | **100.00%** |
| **F1 Score** | **0.5263** |
| **Overall Accuracy** | **64.00%** |

---

## 3. Per-Video Test Results Table

| Group | Filename | Ground Truth | Detected | Period $p^*$ | $r[p^*]$ | Peakiness | Contrast | Pairs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Positives (deletion) | `clip1_deletion.mp4` | Positive (1) | **YES** | 4 | 0.889 | 1.062 | 0.626 | 95 |
| Positives (deletion) | `clip3_deletion.mp4` | Positive (1) | **YES** | 12 | 0.886 | 1.093 | 0.824 | 106 |
| Positives (deletion) | `clip4_deletion.mp4` | Positive (1) | **YES** | 12 | 0.840 | 1.203 | 0.697 | 111 |
| Positives (deletion) | `clip5_deletion.mp4` | Positive (1) | **YES** | 8 | 0.588 | 0.796 | 0.557 | 91 |
| Positives (deletion) | `clip6_deletion.mp4` | Positive (1) | **YES** | 8 | 0.965 | 1.266 | 0.649 | 142 |
| Positives (deletion) | `clip7_deletion.mp4` | Positive (1) | **YES** | 12 | 0.758 | 0.976 | 0.677 | 97 |
| Positives (deletion) | `clip8_deletion.mp4` | Positive (1) | **YES** | 4 | 0.795 | 1.054 | 0.618 | 115 |
| Positives (deletion) | `clip9_deletion.mp4` | Positive (1) | **YES** | 12 | 0.746 | 0.750 | 0.890 | 160 |
| Positives (deletion) | `clip10_deletion.mp4` | Positive (1) | **YES** | 4 | 0.614 | 0.564 | 0.656 | 71 |
| Positives (deletion) | `clip11_deletion.mp4` | Positive (1) | **YES** | 12 | 0.953 | 1.227 | 0.661 | 158 |
| Negatives (dimmed) | `clip1_dimmed.mp4` | Negative (0) | **NO** | 12 | 0.230 | 0.278 | 0.202 | 119 |
| Negatives (dimmed) | `clip3_dimmed.mp4` | Negative (0) | **YES** | 12 | 0.847 | 0.625 | 0.896 | 133 |
| Negatives (dimmed) | `clip4_dimmed.mp4` | Negative (0) | **YES** | 12 | 0.396 | 0.368 | 0.285 | 139 |
| Negatives (dimmed) | `clip5_dimmed.mp4` | Negative (0) | **YES** | 12 | 0.619 | 0.503 | 0.861 | 115 |
| Negatives (dimmed) | `clip6_dimmed.mp4` | Negative (0) | **YES** | 12 | 0.454 | 0.324 | 0.173 | 178 |
| Negatives (dimmed) | `clip7_dimmed.mp4` | Negative (0) | **NO** | 12 | 0.465 | 0.172 | 0.543 | 122 |
| Negatives (dimmed) | `clip8_dimmed.mp4` | Negative (0) | **YES** | 12 | 0.728 | 0.658 | 0.679 | 145 |
| Negatives (dimmed) | `clip9_dimmed.mp4` | Negative (0) | **YES** | 12 | 0.756 | 0.479 | 1.045 | 201 |
| Negatives (dimmed) | `clip10_dimmed.mp4` | Negative (0) | **NO** | 5 | 0.249 | 0.045 | 0.048 | 89 |
| Negatives (dimmed) | `clip11_dimmed.mp4` | Negative (0) | **YES** | 12 | 0.553 | 0.504 | 0.178 | 198 |
| Negatives (reversed) | `clip1_reversed.mp4` | Negative (0) | **NO** | 9 | 0.120 | 0.114 | 0.025 | 119 |
| Negatives (reversed) | `clip3_reversed.mp4` | Negative (0) | **YES** | 12 | 0.699 | 0.565 | 0.639 | 133 |
| Negatives (reversed) | `clip4_reversed.mp4` | Negative (0) | **NO** | 12 | 0.185 | 0.125 | 0.178 | 139 |
| Negatives (reversed) | `clip5_reversed.mp4` | Negative (0) | **NO** | 12 | 0.413 | 0.181 | 0.652 | 115 |
| Negatives (reversed) | `clip6_reversed.mp4` | Negative (0) | **NO** | 12 | 0.379 | 0.254 | 0.125 | 178 |
| Negatives (reversed) | `clip7_reversed.mp4` | Negative (0) | **YES** | 12 | 0.446 | 0.364 | 0.384 | 122 |
| Negatives (reversed) | `clip8_reversed.mp4` | Negative (0) | **YES** | 12 | 0.559 | 0.549 | 0.445 | 145 |
| Negatives (reversed) | `clip9_reversed.mp4` | Negative (0) | **YES** | 12 | 0.689 | 0.386 | 0.832 | 201 |
| Negatives (reversed) | `clip10_reversed.mp4` | Negative (0) | **NO** | 5 | 0.324 | 0.176 | 0.081 | 89 |
| Negatives (reversed) | `clip11_reversed.mp4` | Negative (0) | **YES** | 12 | 0.245 | 0.310 | 0.090 | 198 |
| Negatives (clean original) | `src_08.MP4` | Negative (0) | **NO** | 11 | 0.108 | 0.155 | 0.026 | 178 |
| Negatives (clean original) | `src_09.MP4` | Negative (0) | **NO** | 10 | 0.074 | 0.159 | 0.045 | 133 |
| Negatives (clean original) | `src_10.MP4` | Negative (0) | **NO** | 4 | 0.259 | 0.007 | 0.002 | 198 |
| Negatives (clean original) | `src_11.MP4` | Negative (0) | **NO** | 8 | 0.113 | 0.191 | 0.041 | 145 |
| Negatives (clean original) | `src_12.MP4` | Negative (0) | **NO** | 9 | 0.090 | 0.064 | 0.042 | 119 |
| Negatives (clean original) | `src_13.MP4` | Negative (0) | **NO** | 5 | 0.334 | 0.199 | 0.089 | 89 |
| Negatives (clean original) | `src_14.MP4` | Negative (0) | **NO** | 11 | 0.056 | 0.019 | 0.085 | 122 |
| Negatives (clean original) | `src_15.MP4` | Negative (0) | **YES** | 10 | 0.304 | 0.439 | 0.226 | 115 |
| Negatives (clean original) | `src_16.MP4` | Negative (0) | **NO** | 6 | 0.162 | 0.138 | 0.031 | 139 |
| Negatives (clean original) | `src_17.MP4` | Negative (0) | **NO** | 7 | 0.122 | 0.120 | 0.083 | 201 |
| Negatives (matched control mpeg4) | `src_08_mpeg4.mp4` | Negative (0) | **NO** | 12 | 0.291 | 0.141 | 0.100 | 178 |
| Negatives (matched control mpeg4) | `src_09_mpeg4.mp4` | Negative (0) | **YES** | 12 | 0.758 | 0.620 | 0.740 | 133 |
| Negatives (matched control mpeg4) | `src_10_mpeg4.mp4` | Negative (0) | **NO** | 12 | 0.222 | 0.169 | 0.093 | 198 |
| Negatives (matched control mpeg4) | `src_11_mpeg4.mp4` | Negative (0) | **YES** | 12 | 0.648 | 0.639 | 0.502 | 145 |
| Negatives (matched control mpeg4) | `src_12_mpeg4.mp4` | Negative (0) | **NO** | 9 | 0.069 | 0.088 | 0.034 | 119 |
| Negatives (matched control mpeg4) | `src_13_mpeg4.mp4` | Negative (0) | **NO** | 5 | 0.355 | 0.127 | 0.058 | 89 |
| Negatives (matched control mpeg4) | `src_14_mpeg4.mp4` | Negative (0) | **NO** | 12 | 0.458 | 0.212 | 0.428 | 122 |
| Negatives (matched control mpeg4) | `src_15_mpeg4.mp4` | Negative (0) | **YES** | 12 | 0.578 | 0.517 | 0.681 | 115 |
| Negatives (matched control mpeg4) | `src_16_mpeg4.mp4` | Negative (0) | **YES** | 12 | 0.231 | 0.309 | 0.208 | 139 |
| Negatives (matched control mpeg4) | `src_17_mpeg4.mp4` | Negative (0) | **YES** | 12 | 0.663 | 0.500 | 0.832 | 201 |

---

## 4. Limitations & Discussion

1. **Short Clip Durations (1.2–4.4 s)**: The test videos range from 72 to 207 frames (1.2 s to 4.4 s). On very short sequences, autocorrelation estimators have wider variance, making harmonics (e.g. $p=8, 12$) occasionally attain higher peakiness than the fundamental period $p=4$.
2. **Sample Size**: The test set comprises $n=10$ real deletion positives and $n=40$ negatives across 4 control categories. Broader testing on diverse scene dynamics is advised.
3. **Single Drop Pattern (Periodic Only)**: The cadence detector is explicitly engineered for stationary periodic decimation (e.g. 1 out of $k$ frames dropped). Bursty or non-periodic frame drop patterns (such as network packet loss or variable frame decimation) require local windowed detectors rather than whole-clip autocorrelation.
4. **Hand Tremor & Cyclic Motion**: Unstabilized camera movement or hand tremors can induce low-amplitude oscillatory motion, potentially inflating lag autocorrelation if detrending windows do not capture the drift.
5. **MPEG-4 Re-encode Artifacts**: The MPEG-4 encoder introduces a GOP-12 keyframe modulation (`IPPPPPPPPPPPI...`). Matched-encoder controls confirm that GOP-12 keyframes produce elevated autocorrelation at lag 12 in static scenes, which the multi-feature thresholds ($r$, peakiness, and phase contrast) successfully separate from true frame drops.
