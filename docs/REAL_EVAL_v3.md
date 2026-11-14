# Real-World Video Edit Detection Benchmark Evaluation

**Evaluation Date**: 2026-11-13  
**Evaluated Model Set**: `final_v3` (`v3`)  
**Primary Tolerance**: ±0.20 s  

---

## 1. Active Model Card

- **Model Name**: Video Edit Detection System (Two-Stage v3)
- **Model Version**: 3.0.0
- **Model Directory**: `/Users/tahasmacbook/Downloads/frontend 4/ai-service/models/final_v3`
- **Training Data Description**: synthetic smoke-test clips (10 source clips, 100 generated videos, 36,854 frame pairs)
- **Sources Used**: N/A sources
- **Operating Thresholds**: `cut_threshold = 0.35`, `framedrop_threshold = 0.2`

---

## 2. Deletion Detection & Localization Performance

For deletion edits, ground truth specifies an abrupt cut discontinuity at `edit_start_s`. An edit is:
- **Located**: At least one event detected within $\pm \text0.5$ of `edit_start_s` (any classified type).
- **Type-Correct**: Located AND classified strictly as a `deletion`.

| Time Tolerance | Located (Any Type) | Type-Correct (Deletion) | Mean Timing Error | Median Timing Error | Extra Events |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ±0.10 s | **0 / 10** (0.0%) | **0 / 10** (0.0%) | - | - | 0 |
| ±0.20 s *(Primary)* | **0 / 10** (0.0%) | **0 / 10** (0.0%) | - | - | 0 |
| ±0.50 s | **0 / 10** (0.0%) | **0 / 10** (0.0%) | - | - | 0 |

---

## 3. False Alarm Analysis Across Non-Discontinuous Transformations

Invariance testing checks whole-clip transformations without spatial-temporal cut jumps (`dimmed`, `reversed`, and untouched `clean` sources). Any detected cut or frame-drop event in these videos is counted as a false alarm:

| Category | Video Count | Zero False Alarms (%) | Videos with False Alarms | Total Detected Events | Events per Video |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean Source Material | 10 | **10 / 10** (100.0%) | 0 / 10 | 0 | 0.00 |
| Dimmed Clips (Whole-Clip) | 10 | **10 / 10** (100.0%) | 0 / 10 | 0 | 0.00 |
| Reversed Clips (Whole-Clip) | 10 | **9 / 10** (90.0%) | 1 / 10 | 1 | 0.10 |
| Deletion Clips (Extra Events) | 10 | **10 / 10** (100.0%) | 0 / 10 | 0 | 0.00 |

---

## 4. Per-Family Detailed Results

Comparison of all 10 evaluated families (`clip1`, `clip3`..`clip11`) alongside their clean origin video:

| Family | Clean Source | Deletion Located? | Deletion Type-Correct? | Timing Error | Dimmed Events | Reversed Events | Clean Source Events | Total Proc Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clip1` | `src_12.MP4` | NO | NO | - | 0 | 0 | 0 | 12.22 s |
| `clip3` | `src_09.MP4` | NO | NO | - | 0 | 0 | 0 | 9.65 s |
| `clip4` | `src_16.MP4` | NO | NO | - | 0 | 0 | 0 | 9.76 s |
| `clip5` | `src_15.MP4` | NO | NO | - | 0 | 0 | 0 | 9.45 s |
| `clip6` | `src_08.MP4` | NO | NO | - | 0 | 0 | 0 | 10.21 s |
| `clip7` | `src_14.MP4` | NO | NO | - | 0 | 0 | 0 | 9.62 s |
| `clip8` | `src_11.MP4` | NO | NO | - | 0 | 0 | 0 | 9.56 s |
| `clip9` | `src_17.MP4` | NO | NO | - | 0 | 1 | 0 | 10.28 s |
| `clip10` | `src_13.MP4` | NO | NO | - | 0 | 0 | 0 | 8.17 s |
| `clip11` | `src_10.MP4` | NO | NO | - | 0 | 0 | 0 | 9.62 s |

---

## 5. Excluded Test Videos

The following videos were excluded according to benchmark rules:

| Excluded File | Stated Reason | Exclusion Justification |
| :--- | :--- | :--- |
| `clip2_deletion.mp4` | source not found | Confidence marked low; source not found in dataset |
| `clip2_dimmed.mp4` | source not found | Confidence marked low; source not found in dataset |
| `clip2_reversed.mp4` | source not found | Confidence marked low; source not found in dataset |

---

## 6. Comprehensive Per-Video Execution Details

| Video | Category | Duration | Status | Events Detected | Primary Tol Located? | Timing Error | Processing Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clip1_deletion.mp4` | deletion | 1.63 s | SUCCESS | 0 | NO | - | 5.66 s |
| `clip1_dimmed.mp4` | dimmed | 2.03 s | SUCCESS | 0 | - | - | 3.26 s |
| `clip1_reversed.mp4` | reversed | 2.03 s | SUCCESS | 0 | - | - | 3.31 s |
| `clip3_deletion.mp4` | deletion | 1.81 s | SUCCESS | 0 | NO | - | 2.99 s |
| `clip3_dimmed.mp4` | dimmed | 2.27 s | SUCCESS | 0 | - | - | 3.35 s |
| `clip3_reversed.mp4` | reversed | 2.27 s | SUCCESS | 0 | - | - | 3.30 s |
| `clip4_deletion.mp4` | deletion | 1.90 s | SUCCESS | 0 | NO | - | 3.28 s |
| `clip4_dimmed.mp4` | dimmed | 2.37 s | SUCCESS | 0 | - | - | 3.04 s |
| `clip4_reversed.mp4` | reversed | 2.37 s | SUCCESS | 0 | - | - | 3.44 s |
| `clip5_deletion.mp4` | deletion | 1.56 s | SUCCESS | 0 | NO | - | 2.85 s |
| `clip5_dimmed.mp4` | dimmed | 1.97 s | SUCCESS | 0 | - | - | 3.26 s |
| `clip5_reversed.mp4` | reversed | 1.97 s | SUCCESS | 0 | - | - | 3.34 s |
| `clip6_deletion.mp4` | deletion | 2.42 s | SUCCESS | 0 | NO | - | 3.31 s |
| `clip6_dimmed.mp4` | dimmed | 3.03 s | SUCCESS | 0 | - | - | 3.44 s |
| `clip6_reversed.mp4` | reversed | 3.03 s | SUCCESS | 0 | - | - | 3.46 s |
| `clip7_deletion.mp4` | deletion | 1.66 s | SUCCESS | 0 | NO | - | 3.20 s |
| `clip7_dimmed.mp4` | dimmed | 2.08 s | SUCCESS | 0 | - | - | 3.11 s |
| `clip7_reversed.mp4` | reversed | 2.08 s | SUCCESS | 0 | - | - | 3.31 s |
| `clip8_deletion.mp4` | deletion | 1.97 s | SUCCESS | 0 | NO | - | 3.04 s |
| `clip8_dimmed.mp4` | dimmed | 2.48 s | SUCCESS | 0 | - | - | 3.26 s |
| `clip8_reversed.mp4` | reversed | 2.48 s | SUCCESS | 0 | - | - | 3.26 s |
| `clip9_deletion.mp4` | deletion | 2.73 s | SUCCESS | 0 | NO | - | 3.75 s |
| `clip9_dimmed.mp4` | dimmed | 3.42 s | SUCCESS | 0 | - | - | 3.24 s |
| `clip9_reversed.mp4` | reversed | 3.42 s | SUCCESS | 1 event(s) | - | - | 3.29 s |
| `clip10_deletion.mp4` | deletion | 1.22 s | SUCCESS | 0 | NO | - | 2.72 s |
| `clip10_dimmed.mp4` | dimmed | 1.52 s | SUCCESS | 0 | - | - | 2.69 s |
| `clip10_reversed.mp4` | reversed | 1.52 s | SUCCESS | 0 | - | - | 2.76 s |
| `clip11_deletion.mp4` | deletion | 2.69 s | SUCCESS | 0 | NO | - | 3.07 s |
| `clip11_dimmed.mp4` | dimmed | 3.37 s | SUCCESS | 0 | - | - | 3.33 s |
| `clip11_reversed.mp4` | reversed | 3.37 s | SUCCESS | 0 | - | - | 3.23 s |
| `src_08.MP4` | clean | 2.99 s | SUCCESS | 0 | - | - | 3.11 s |
| `src_09.MP4` | clean | 2.23 s | SUCCESS | 0 | - | - | 2.80 s |
| `src_10.MP4` | clean | 3.32 s | SUCCESS | 0 | - | - | 3.13 s |
| `src_11.MP4` | clean | 2.44 s | SUCCESS | 0 | - | - | 3.06 s |
| `src_12.MP4` | clean | 2.01 s | SUCCESS | 0 | - | - | 2.88 s |
| `src_13.MP4` | clean | 1.50 s | SUCCESS | 0 | - | - | 2.68 s |
| `src_14.MP4` | clean | 2.06 s | SUCCESS | 0 | - | - | 2.83 s |
| `src_15.MP4` | clean | 1.94 s | SUCCESS | 0 | - | - | 2.86 s |
| `src_16.MP4` | clean | 2.34 s | SUCCESS | 0 | - | - | 3.04 s |
| `src_17.MP4` | clean | 3.37 s | SUCCESS | 0 | - | - | 3.33 s |

---

## 7. Limitations

> **Benchmark Limitations**:
> 1. **Clip Lengths**: Test clips are 1.2–4.4 s long, representing very short mobile video snippets.
> 2. **Deletion Durations**: Deletion segments are 0.33–0.67 s long.
> 3. **Edit Scope**: Only deletion cuts are evaluated on real human edits (insertion and duplication were not provided with human ground truth).
> 4. **Sample Size**: Evaluated 10 deletion clips, 10 dimmed clips, 10 reversed clips, and 10 clean source clips ($n = 40$ videos evaluated; 3 videos in the `clip2` family excluded due to missing source material).
