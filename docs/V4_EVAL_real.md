# Video Edit Detection Evaluation Report: Model Set `real` (`final_real`)

- **Evaluation Timestamp**: 2026-11-17 03:38:50
- **Model Set**: `real` (`final_real`)
- **Videos Directory**: `/Users/tahasmacbook/fyp_data/v4_real_edits/videos` (39 videos evaluated)
- **Labels File**: `/Users/tahasmacbook/fyp_data/v4_real_edits/labels_clean.csv` (39 consistent, 0 doubtful)
- **Primary Evaluation Tolerance**: `±0.30 s`

## 1. Junction Localization & Type Correctness Performance

Scoring follows strict benchmark protocol:
- **Deletion**: 1 junction at cut time.
- **Insertion**: 2 junctions (start and end). Type-correct requires an insertion event spanning both boundaries within tolerance.
- **Duplication**: 1 junction at start of second copy. Type-correct requires a duplication event starting within tolerance.
- **Reversal Segment**: 2 junctions (both ends evaluated for location only).
- **Confidence Intervals**: Exact Clopper-Pearson 95% CIs computed per independent scene.

| Family | Junctions | Scenes | Tol (s) | Located (count / %) | Scene Loc CI (95%) | Type-Correct (count / %) | Scene Typ CI (95%) | Chance Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| deletion | 7 | 6 | ±0.15 s | 6/7 (85.7%) | [54.1%, 100.0%] | 2/7 (28.6%) | [4.3%, 77.7%] | 7.4% |
| **deletion** | 7 | 6 | **±0.30 s** | 6/7 (85.7%) | [54.1%, 100.0%] | 2/7 (28.6%) | [4.3%, 77.7%] | 14.4% |
| deletion | 7 | 6 | ±0.60 s | 6/7 (85.7%) | [54.1%, 100.0%] | 2/7 (28.6%) | [4.3%, 77.7%] | 25.3% |
| insertion | 14 | 7 | ±0.15 s | 14/14 (100.0%) | [59.0%, 100.0%] | 14/14 (100.0%) | [59.0%, 100.0%] | 8.5% |
| **insertion** | 14 | 7 | **±0.30 s** | 14/14 (100.0%) | [59.0%, 100.0%] | 14/14 (100.0%) | [59.0%, 100.0%] | 16.0% |
| insertion | 14 | 7 | ±0.60 s | 14/14 (100.0%) | [59.0%, 100.0%] | 14/14 (100.0%) | [59.0%, 100.0%] | 28.5% |
| duplication | 7 | 7 | ±0.15 s | 6/7 (85.7%) | [42.1%, 99.6%] | 3/7 (42.9%) | [9.9%, 81.6%] | 8.4% |
| **duplication** | 7 | 7 | **±0.30 s** | 7/7 (100.0%) | [59.0%, 100.0%] | 3/7 (42.9%) | [9.9%, 81.6%] | 15.5% |
| duplication | 7 | 7 | ±0.60 s | 7/7 (100.0%) | [59.0%, 100.0%] | 3/7 (42.9%) | [9.9%, 81.6%] | 28.1% |
| reversal_segment | 14 | 7 | ±0.15 s | 14/14 (100.0%) | [59.0%, 100.0%] | N/A (loc only) | N/A | 6.9% |
| **reversal_segment** | 14 | 7 | **±0.30 s** | 14/14 (100.0%) | [59.0%, 100.0%] | N/A (loc only) | N/A | 13.3% |
| reversal_segment | 14 | 7 | ±0.60 s | 14/14 (100.0%) | [59.0%, 100.0%] | N/A (loc only) | N/A | 25.5% |

### Extra Events on Edited Clips (at primary tolerance `±0.30 s`)

| Family | Clips Evaluated | Total Extra Events | Extra Events / Video |
| :--- | :---: | :---: | :---: |
| `deletion` | 6 | 23 | **3.83** |
| `insertion` | 7 | 24 | **3.43** |
| `duplication` | 7 | 24 | **3.43** |
| `reversal_segment` | 7 | 12 | **1.71** |

## 2. Event Type Confusion Matrix (at primary tolerance `±0.30 s`)

Shows system classification outcomes for each labelled ground truth edit type:

| Labelled Edit Type | `deletion` | `scene_cut` | `insertion` | `duplication` | `frame_drop` | `missed` | Total Junctions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **deletion** | 2 | 2 | 2 | 0 | 0 | 1 | **7** |
| **insertion** | 0 | 0 | 13 | 0 | 1 | 0 | **14** |
| **duplication** | 2 | 0 | 2 | 2 | 1 | 0 | **7** |
| **reversal_segment** | 8 | 4 | 2 | 0 | 0 | 0 | **14** |

## 3. False Alarm Rates on Negative Groups (Invariance Testing)

Videos in these negative groups contain whole-clip transformations without temporal edit junctions:

| Negative Group | Description | Videos | Clean Videos (0 events) | Videos with FA (>=1) | Total FA Events | Events / Video |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `natural_lighting_change` | Natural lighting step / exposure changes | 3 | 0/3 (0.0%) | 3 | 9 | **3.00** |
| `blur_whole_clip` | Whole-clip Gaussian spatial blur | 3 | 1/3 (33.3%) | 2 | 6 | **2.00** |
| `reversal_whole` | Whole-clip time-reversal | 5 | 2/5 (40.0%) | 3 | 14 | **2.80** |

## 4. Cadence (Periodic Frame Removal) Negatives Check

All V4 videos are clean from periodic frame removal; any detection by `cadence_v2` is a false alarm.

| Video Group | Total Videos | Cadence False Alarms | False Alarm Rate |
| :--- | :---: | :---: | :---: |
| `blur_whole_clip` | 3 | 0 | 0.0% |
| `deletion` | 7 | 0 | 0.0% |
| `duplication` | 7 | 0 | 0.0% |
| `insertion` | 7 | 0 | 0.0% |
| `natural_lighting_change` | 3 | 3 | 100.0% |
| `reversal_segment` | 7 | 0 | 0.0% |
| `reversal_whole` | 5 | 0 | 0.0% |
| **TOTAL** | **39** | **3** | **7.7%** |

### Cadence Flagged Files:
- `dimmed_clip_01.mov`: Period `P=4`, Comb=0.967, Peakiness=1.276, Phase=1.4325
- `dimmed_clip_02.mov`: Period `P=5`, Comb=0.363, Peakiness=0.384, Phase=0.0884
- `dimmed_clip_03.mov`: Period `P=5`, Comb=0.397, Peakiness=0.414, Phase=0.0965

## 5. Doubtful Rows in Labels

No rows were marked as `DOUBTFUL` in `labels_clean.csv`. All 39 video annotations are consistent.

## 6. Execution Speed & NFR-02 Compliance

| Video Workload | Duration | Elapsed Time | Time / min Video | NFR-02 (<30s/min) | Decode (s) | Features (s) | Models (s) | Cadence (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blurred_clip_01.mp4` | 15.00s | 13.17s | **52.70s** | **FAIL** | 2.14s | 5.65s | 3.08s | 2.29s |
| `blurred_clip_02.mp4` | 15.00s | 9.03s | **36.14s** | **FAIL** | 1.65s | 5.27s | 0.08s | 2.01s |
| `blurred_clip_03.mp4` | 15.00s | 9.48s | **37.90s** | **FAIL** | 1.93s | 5.52s | 0.07s | 1.94s |
| `center_reverse_clip_03.mov` | 15.00s | 7.42s | **29.70s** | **PASS** | 1.17s | 5.18s | 0.07s | 0.98s |
| `center_reverse_clip_09.mov` | 15.00s | 6.52s | **26.07s** | **PASS** | 1.25s | 4.22s | 0.07s | 0.95s |
| `center_reverse_clip_10.mov` | 15.00s | 8.15s | **32.60s** | **FAIL** | 1.23s | 5.56s | 0.06s | 1.29s |
| `center_reverse_clip_12.mov` | 15.00s | 8.96s | **35.85s** | **FAIL** | 1.27s | 6.12s | 0.08s | 1.47s |
| `center_reverse_clip_15.mov` | 15.00s | 10.20s | **40.79s** | **FAIL** | 1.50s | 7.00s | 0.08s | 1.60s |
| `center_reverse_clip_17.mov` | 15.00s | 10.81s | **43.25s** | **FAIL** | 1.88s | 7.41s | 0.08s | 1.40s |
| `center_reverse_clip_18.mov` | 15.00s | 7.14s | **28.58s** | **PASS** | 0.64s | 5.81s | 0.06s | 0.62s |
| `deletion_clip_02.mov` | 15.00s | 5.71s | **22.84s** | **PASS** | 1.07s | 3.74s | 0.05s | 0.83s |
| `deletion_clip_03.mov` | 15.00s | 7.21s | **28.83s** | **PASS** | 1.11s | 5.04s | 0.06s | 0.97s |
| `deletion_clip_05.mov` | 15.00s | 7.15s | **28.61s** | **PASS** | 1.25s | 4.69s | 0.07s | 1.11s |
| `deletion_clip_07.mov` | 15.00s | 7.82s | **31.28s** | **FAIL** | 1.34s | 5.19s | 0.09s | 1.15s |
| `deletion_clip_09.mov` | 15.00s | 5.94s | **23.76s** | **PASS** | 1.03s | 3.97s | 0.08s | 0.83s |
| `deletion_clip_17.mov` | 15.00s | 9.46s | **37.84s** | **FAIL** | 1.38s | 6.35s | 0.10s | 1.58s |
| `deletion_clip_17_b.mov` | 15.00s | 11.26s | **45.06s** | **FAIL** | 1.57s | 7.64s | 0.11s | 1.90s |
| `dimmed_clip_01.mov` | 15.00s | 20.39s | **81.57s** | **FAIL** | 5.54s | 9.39s | 0.09s | 5.34s |
| `dimmed_clip_02.mov` | 15.00s | 13.10s | **52.40s** | **FAIL** | 3.38s | 6.40s | 0.06s | 3.23s |
| `dimmed_clip_03.mov` | 15.00s | 13.56s | **54.24s** | **FAIL** | 3.06s | 6.39s | 0.08s | 4.01s |
| `duplication_clip_01.mov` | 15.00s | 7.52s | **30.07s** | **FAIL** | 1.28s | 4.87s | 0.14s | 1.22s |
| `duplication_clip_04.mov` | 15.00s | 11.38s | **45.52s** | **FAIL** | 1.97s | 7.79s | 0.07s | 1.53s |
| `duplication_clip_07.mov` | 15.00s | 9.55s | **38.19s** | **FAIL** | 1.48s | 6.51s | 0.08s | 1.42s |
| `duplication_clip_08.mov` | 15.00s | 7.26s | **29.04s** | **PASS** | 1.05s | 4.95s | 0.10s | 1.14s |
| `duplication_clip_15.mov` | 15.00s | 8.97s | **35.88s** | **FAIL** | 1.25s | 6.37s | 0.07s | 1.25s |
| `duplication_clip_17.mov` | 15.00s | 10.66s | **42.64s** | **FAIL** | 1.66s | 7.22s | 0.08s | 1.67s |
| `duplication_clip_19.mov` | 15.00s | 7.69s | **30.77s** | **FAIL** | 0.71s | 6.18s | 0.13s | 0.66s |
| `insertion_clip_05.mov` | 15.00s | 9.52s | **38.09s** | **FAIL** | 1.51s | 6.33s | 0.09s | 1.56s |
| `insertion_clip_07.mov` | 15.00s | 12.09s | **48.35s** | **FAIL** | 1.79s | 8.13s | 0.13s | 1.95s |
| `insertion_clip_08.mov` | 15.00s | 9.37s | **37.48s** | **FAIL** | 1.54s | 6.41s | 0.09s | 1.31s |
| `insertion_clip_12.mov` | 15.00s | 10.10s | **40.41s** | **FAIL** | 1.65s | 6.97s | 0.06s | 1.42s |
| `insertion_clip_16.mov` | 15.00s | 8.21s | **32.82s** | **FAIL** | 1.26s | 5.58s | 0.07s | 1.25s |
| `insertion_clip_17.mov` | 15.00s | 9.88s | **39.52s** | **FAIL** | 1.51s | 6.88s | 0.10s | 1.33s |
| `insertion_clip_18.mov` | 15.00s | 8.38s | **33.52s** | **FAIL** | 0.85s | 6.51s | 0.08s | 0.91s |
| `reversion_clip_12.mov` | 15.00s | 10.55s | **42.19s** | **FAIL** | 1.58s | 7.16s | 0.09s | 1.68s |
| `reversion_clip_13.mov` | 15.00s | 12.44s | **49.74s** | **FAIL** | 1.88s | 8.47s | 0.10s | 1.94s |
| `reversion_clip_15.mov` | 15.00s | 9.47s | **37.88s** | **FAIL** | 1.59s | 6.50s | 0.06s | 1.31s |
| `reversion_clip_17.mov` | 15.00s | 8.56s | **34.24s** | **FAIL** | 1.28s | 6.08s | 0.07s | 1.09s |
| `reversion_clip_18.mov` | 15.00s | 6.63s | **26.50s** | **PASS** | 0.67s | 5.31s | 0.06s | 0.57s |

- **Median Execution Time**: `9.37 s`
- **Median Time per Minute of Video**: `37.48 s / min` (NFR-02 Target: `< 30 s / min`)

## 7. Limitations

1. **Labels Inferred by Agent**: Ground truth labels were inferred algorithmically by an agent and have not yet been manually verified by the dataset author (pending partner confirmation).
2. **Synthetic FFmpeg Scripts**: Edits were generated using programmatic ffmpeg scripts produced by one person using a single encoder, which may not capture full human editing variability.
3. **Clip Durations**: Clips are relatively short (~15 s), limiting long-range temporal context and multi-scale cadence validation.
4. **Sample Size & Scene Sharing**: Sample sizes per edit family are modest ($N=6\text{--}7$ per family), and source scenes are shared across multiple edit families, meaning scenes are not statistically independent across families.
5. **Zero Tuning on V4**: V4 real edits data was strictly held out and not used for any feature tuning, model training, threshold calibration, or hyperparameter selection.
