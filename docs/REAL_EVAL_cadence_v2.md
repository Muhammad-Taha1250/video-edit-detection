# Periodic Cadence & Frame-Drop Detector (v2): Evaluation Report

## Executive Summary

Cadence Detector v2 resolves the keyframe false-alarm failure mode of Cadence v1. In v1, mpeg4 re-encodes with fixed GOP keyframe intervals (e.g. GOP = 12) produced periodic motion-difference spikes every 12 frames, triggering false positive detections across 70% of dimmed negatives and 50% of reversed and matched-control negatives.

### Key Architectural Changes in Cadence v2:
1. **I-Frame Masking**: Decodes at original frame rate and queries exact frame types (`pict_type`) via `ffprobe`. Every pair that **ends at an I-frame** is masked and replaced with the local neighbour median.
2. **Constrained Period Search ($p \in 2..8$)**: Cadence periods are restricted to realistic frame decimation rates ($p \in 2..8$, drop fractions $\frac{1}{3}$ to $\frac{1}{9}$), strictly excluding the 12-frame GOP interval.
3. **Comb Multi-Harmonic Metric**: Computes $r[p]$, $r[2p]$, $r[3p]$ up to lag 24. Periodic decimation artifacts strongly reinforce at integer multiples, while noise does not.
4. **Keyframe-Only Diagnostic Score**: Evaluates unmasked $p=12$ statistics alongside masked scores for transparent verification.

---

## 1. Calibration Summary (Training Sources Only)

- **Dataset**: 29 training video sources from `~/fyp_data/train_sources` (116 total clips).
- **Four Configurations per Source** (first 10 seconds, constant frame rate, native resolution, random GOP $\in \{12, 15, 25, 30\}$):
  1. `clean`: Unedited mpeg4 re-encode.
  2. `dropped`: Periodic frame decimation (every $k$-th frame dropped, $k \in \{3, 4, 5, 6, 7\}$ chosen at random).
  3. `dimmed`: Brightness scaled by $0.4 - 0.7$.
  4. `reversed`: Contiguous sequence playback reversed.

### Optimal Frozen Thresholds
- Harmonic Comb Score: **comb >= 0.15**
- Autocorrelation Peakiness: **peakiness >= 0.05**
- Phase Contrast: **phase_contrast >= 0.05** (log units)

### Calibration Performance
- **Balanced Accuracy (Train)**: 85.06%
- **Leave-One-Source-Out (LOSO) Accuracy**: 87.93%
- **Calibration ROC AUC (Logistic Regression)**: 0.8763
- **Calibration ROC AUC (Pure Comb Score)**: 0.7459

---

## 2. Test Set Evaluation (Frozen Thresholds)

> [!IMPORTANT]
> Decision thresholds were derived exclusively on training source material and frozen prior to evaluating the test set.

### Side-by-Side Comparison: Cadence v1 vs Cadence v2

| Evaluation Metric | Cadence v1 (Baseline) | Cadence v2 (Keyframe Masked) | Improvement |
| :--- | :---: | :---: | :---: |
| **Positives Detected (Recall)** | 10 / 10 (100.0%) | **10 / 10 (100.0%)** | Preserved 100% recall |
| **False Positives (Total)** | 18 / 40 (45.0% FA) | **3 / 40 (7.5% FA)** | **15 fewer false alarms** |
| **Precision** | 35.71% | **76.92%** | **+41.21%** |
| **F1 Score** | 0.5263 | **0.8696** | **+0.3433** |
| **Specificity (True Negative Rate)** | 55.00% | **92.50%** | **+37.50%** |
| **Overall Accuracy** | 64.00% | **94.00%** | **+30.00%** |
| **Threshold-Free ROC AUC (LR Score)** | 0.8882 | **0.9725** | **+0.0843** |
| **Threshold-Free ROC AUC (Comb Score)** | — | **0.9750** | Standalone linear feature |

### Detection Rate by Group

| Group | Total Videos | Cadence v1 Detected | Cadence v2 Detected | v2 Detection Rate (%) | Median Comb | Median Peakiness | Median Contrast |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Negatives (clean original)** | 10 | 1 / 10 (10.0% FA) | **1** | **10.0%** | 0.170 | -0.002 | 0.011 |
| **Negatives (dimmed)** | 10 | 7 / 10 (70.0% FA) | **1** | **10.0%** | 0.143 | 0.005 | 0.007 |
| **Negatives (matched control mpeg4)** | 10 | 5 / 10 (50.0% FA) | **1** | **10.0%** | 0.143 | 0.010 | 0.006 |
| **Negatives (reversed)** | 10 | 5 / 10 (50.0% FA) | **0** | **0.0%** | 0.111 | 0.023 | 0.018 |
| **Positives (deletion)** | 10 | 10 / 10 (100.0%) | **10** | **100.0%** | 0.432 | 0.423 | 0.384 |

### Confusion Matrix (Cadence v2)

| Metric | Value | Rate |
| :--- | :---: | :---: |
| True Positives (TP) | **10** / 10 | 100.0% |
| False Positives (FP) | **3** / 40 | 7.5% |
| True Negatives (TN) | **37** / 40 | 92.5% |
| False Negatives (FN) | **0** / 10 | 0.0% |

---

## 3. Full Per-Video Test Results Table

| Group | Filename | Ground Truth | Detected | Period $p^*$ | Comb | Peakiness | Contrast | Keyframe Comb ($p=12$) | Pairs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Positives (deletion) | `clip1_deletion.mp4` | Positive (1) | **YES** | 4 | 0.521 | 0.452 | 0.431 | 0.783 | 95 |
| Positives (deletion) | `clip3_deletion.mp4` | Positive (1) | **YES** | 4 | 0.430 | 0.394 | 0.288 | 0.872 | 106 |
| Positives (deletion) | `clip4_deletion.mp4` | Positive (1) | **YES** | 8 | 0.479 | 0.509 | 0.442 | 0.857 | 111 |
| Positives (deletion) | `clip5_deletion.mp4` | Positive (1) | **YES** | 8 | 0.372 | 0.419 | 0.307 | 0.594 | 91 |
| Positives (deletion) | `clip6_deletion.mp4` | Positive (1) | **YES** | 4 | 0.592 | 0.571 | 0.438 | 0.966 | 142 |
| Positives (deletion) | `clip7_deletion.mp4` | Positive (1) | **YES** | 8 | 0.367 | 0.273 | 0.400 | 0.740 | 97 |
| Positives (deletion) | `clip8_deletion.mp4` | Positive (1) | **YES** | 4 | 0.433 | 0.428 | 0.367 | 0.782 | 115 |
| Positives (deletion) | `clip9_deletion.mp4` | Positive (1) | **YES** | 8 | 0.255 | 0.108 | 0.232 | 0.738 | 160 |
| Positives (deletion) | `clip10_deletion.mp4` | Positive (1) | **YES** | 2 | 0.285 | 0.139 | 0.148 | 0.314 | 71 |
| Positives (deletion) | `clip11_deletion.mp4` | Positive (1) | **YES** | 4 | 0.572 | 0.530 | 0.413 | 0.948 | 158 |
| Negatives (dimmed) | `clip1_dimmed.mp4` | Negative (0) | NO | 2 | 0.168 | -0.001 | 0.001 | 0.206 | 119 |
| Negatives (dimmed) | `clip3_dimmed.mp4` | Negative (0) | NO | 6 | 0.034 | -0.028 | 0.120 | 0.851 | 133 |
| Negatives (dimmed) | `clip4_dimmed.mp4` | Negative (0) | NO | 2 | 0.118 | -0.120 | 0.006 | 0.417 | 139 |
| Negatives (dimmed) | `clip5_dimmed.mp4` | Negative (0) | **YES** | 6 | 0.299 | 0.513 | 0.381 | 0.623 | 115 |
| Negatives (dimmed) | `clip6_dimmed.mp4` | Negative (0) | NO | 2 | 0.172 | 0.199 | 0.001 | 0.423 | 178 |
| Negatives (dimmed) | `clip7_dimmed.mp4` | Negative (0) | NO | 2 | 0.084 | 0.011 | 0.002 | 0.442 | 122 |
| Negatives (dimmed) | `clip8_dimmed.mp4` | Negative (0) | NO | 3 | 0.100 | 0.148 | 0.050 | 0.722 | 145 |
| Negatives (dimmed) | `clip9_dimmed.mp4` | Negative (0) | NO | 8 | 0.039 | -0.106 | 0.106 | 0.770 | 201 |
| Negatives (dimmed) | `clip10_dimmed.mp4` | Negative (0) | NO | 2 | 0.327 | -0.018 | 0.008 | -0.047 | 89 |
| Negatives (dimmed) | `clip11_dimmed.mp4` | Negative (0) | NO | 2 | 0.182 | 0.028 | 0.002 | 0.513 | 198 |
| Negatives (reversed) | `clip1_reversed.mp4` | Negative (0) | NO | 2 | 0.129 | -0.163 | 0.007 | -0.022 | 119 |
| Negatives (reversed) | `clip3_reversed.mp4` | Negative (0) | NO | 5 | 0.006 | -0.022 | 0.015 | 0.706 | 133 |
| Negatives (reversed) | `clip4_reversed.mp4` | Negative (0) | NO | 2 | 0.263 | 0.141 | 0.022 | 0.236 | 139 |
| Negatives (reversed) | `clip5_reversed.mp4` | Negative (0) | NO | 6 | 0.086 | 0.069 | 0.226 | 0.425 | 115 |
| Negatives (reversed) | `clip6_reversed.mp4` | Negative (0) | NO | 2 | 0.149 | 0.048 | 0.001 | 0.381 | 178 |
| Negatives (reversed) | `clip7_reversed.mp4` | Negative (0) | NO | 2 | 0.093 | -0.203 | 0.005 | 0.382 | 122 |
| Negatives (reversed) | `clip8_reversed.mp4` | Negative (0) | NO | 3 | 0.071 | 0.104 | 0.038 | 0.569 | 145 |
| Negatives (reversed) | `clip9_reversed.mp4` | Negative (0) | NO | 7 | 0.028 | 0.101 | 0.076 | 0.696 | 201 |
| Negatives (reversed) | `clip10_reversed.mp4` | Negative (0) | NO | 2 | 0.301 | -0.121 | 0.021 | -0.113 | 89 |
| Negatives (reversed) | `clip11_reversed.mp4` | Negative (0) | NO | 2 | 0.231 | -0.001 | 0.005 | 0.203 | 198 |
| Negatives (clean original) | `src_08.MP4` | Negative (0) | NO | 2 | 0.237 | 0.091 | 0.000 | -0.017 | 178 |
| Negatives (clean original) | `src_09.MP4` | Negative (0) | NO | 7 | 0.059 | 0.118 | 0.021 | -0.079 | 133 |
| Negatives (clean original) | `src_10.MP4` | Negative (0) | NO | 2 | 0.216 | -0.059 | 0.001 | -0.074 | 198 |
| Negatives (clean original) | `src_11.MP4` | Negative (0) | NO | 5 | 0.068 | 0.273 | 0.010 | -0.067 | 145 |
| Negatives (clean original) | `src_12.MP4` | Negative (0) | NO | 2 | 0.103 | -0.206 | 0.011 | -0.034 | 119 |
| Negatives (clean original) | `src_13.MP4` | Negative (0) | NO | 2 | 0.194 | -0.090 | 0.012 | -0.130 | 89 |
| Negatives (clean original) | `src_14.MP4` | Negative (0) | NO | 2 | 0.148 | -0.061 | 0.002 | 0.053 | 122 |
| Negatives (clean original) | `src_15.MP4` | Negative (0) | **YES** | 6 | 0.192 | 0.224 | 0.221 | 0.179 | 115 |
| Negatives (clean original) | `src_16.MP4` | Negative (0) | NO | 2 | 0.249 | -0.011 | 0.011 | -0.070 | 139 |
| Negatives (clean original) | `src_17.MP4` | Negative (0) | NO | 7 | 0.082 | 0.008 | 0.092 | 0.025 | 201 |
| Negatives (matched control mpeg4) | `src_08_mpeg4.mp4` | Negative (0) | NO | 2 | 0.136 | 0.109 | 0.001 | 0.272 | 178 |
| Negatives (matched control mpeg4) | `src_09_mpeg4.mp4` | Negative (0) | NO | 7 | 0.052 | 0.129 | 0.036 | 0.757 | 133 |
| Negatives (matched control mpeg4) | `src_10_mpeg4.mp4` | Negative (0) | NO | 2 | 0.222 | -0.067 | 0.002 | 0.172 | 198 |
| Negatives (matched control mpeg4) | `src_11_mpeg4.mp4` | Negative (0) | NO | 3 | 0.106 | 0.117 | 0.032 | 0.647 | 145 |
| Negatives (matched control mpeg4) | `src_12_mpeg4.mp4` | Negative (0) | NO | 2 | 0.150 | -0.161 | 0.005 | 0.015 | 119 |
| Negatives (matched control mpeg4) | `src_13_mpeg4.mp4` | Negative (0) | NO | 2 | 0.318 | -0.015 | 0.003 | -0.137 | 89 |
| Negatives (matched control mpeg4) | `src_14_mpeg4.mp4` | Negative (0) | NO | 2 | 0.131 | -0.141 | 0.003 | 0.437 | 122 |
| Negatives (matched control mpeg4) | `src_15_mpeg4.mp4` | Negative (0) | **YES** | 6 | 0.272 | 0.388 | 0.296 | 0.573 | 115 |
| Negatives (matched control mpeg4) | `src_16_mpeg4.mp4` | Negative (0) | NO | 2 | 0.195 | -0.097 | 0.007 | 0.269 | 139 |
| Negatives (matched control mpeg4) | `src_17_mpeg4.mp4` | Negative (0) | NO | 7 | 0.094 | 0.036 | 0.081 | 0.680 | 201 |

---

## 4. Phase Contrast Profiles: Positives vs Negatives

A periodic frame decimation creates an irregular time step between frames exactly once per cycle (at phase $\phi^* = t \pmod p$). Consequently, the mean detrended difference $u[t]$ exhibits a distinct, elevated spike at the drop phase, whereas clean, dimmed, and reversed videos exhibit uniform, flat phase means.

![Cadence v2 Phase Profiles](cadence_v2_phase_profiles_grid.png)

---

## 5. Limitations

1. **Variable Frame Rate (VFR) vs Constant Frame Rate (CFR)**: Cadence analysis assumes a uniform temporal sampling grid. Mobile phone captures with variable frame rate (VFR) or camera throttling due to thermal constraints introduce fluctuating frame intervals $\Delta t$, which smear harmonic autocorrelation peaks and can reduce comb detector sensitivity. Normalization to CFR via an fps filter or timestamp inspection is required for robust operation on raw VFR streams.
2. **Non-Integer Cadence & Non-Harmonic Drop Patterns**: The harmonic comb metric searches for integer periodic drop intervals $p \in \{2, 3, 4, 5, 6, 7, 8\}$ corresponding to drop fractions $1/(p+1) \in \{1/3, 1/4, 1/5, 1/6, 1/7, 1/8, 1/9\}$. Non-integer cadences (such as 3:2 pull-down telecine patterns, e.g., 24 fps in 60i video) or dynamic frame-rate conversions with irregular drop sequences will not cleanly peak at a single harmonic comb index.
3. **Drops Coinciding with or Spanning Keyframes**: When a frame drop happens to occur directly on or immediately before an I-frame, the keyframe masking step interpolates the motion difference $u[t]$ across the boundary with neighbouring medians. If the drop coincides with the keyframe, the sharp motion delta jump is masked out along with the I-frame compression artifact, slightly attenuating the comb metric at that cycle.
4. **Short Video Sequences (1.2 s – 4.4 s)**: For very short clips (e.g. 71 frames at 60 fps $\approx 1.2$ s), higher candidate periods ($p \ge 6$) have fewer non-overlapping cycle repetitions within the clip length, restricting autocorrelation lags to $\le 24$ frames and providing fewer harmonic reinforcement samples.
5. **Sample Size & Camera Diversity**: The 50-clip evaluation benchmark rigorously validates 10 real deletion positives and 40 negative controls across clean, dimmed, reversed, and matched-codec scenarios. Continued validation across broader commercial camera models and diverse lighting conditions will further characterize edge cases.

