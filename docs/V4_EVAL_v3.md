# Video Edit Detection Evaluation Report: Model Set `v3` (`final_v3`)

- **Evaluation Timestamp**: 2026-11-17 03:32:16
- **Model Set**: `v3` (`final_v3`)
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
| deletion | 7 | 6 | ±0.15 s | 7/7 (100.0%) | [54.1%, 100.0%] | 2/7 (28.6%) | [4.3%, 77.7%] | 2.4% |
| **deletion** | 7 | 6 | **±0.30 s** | 7/7 (100.0%) | [54.1%, 100.0%] | 2/7 (28.6%) | [4.3%, 77.7%] | 5.2% |
| deletion | 7 | 6 | ±0.60 s | 7/7 (100.0%) | [54.1%, 100.0%] | 2/7 (28.6%) | [4.3%, 77.7%] | 10.2% |
| insertion | 14 | 7 | ±0.15 s | 13/14 (92.9%) | [59.0%, 100.0%] | 12/14 (85.7%) | [42.1%, 99.6%] | 3.6% |
| **insertion** | 14 | 7 | **±0.30 s** | 13/14 (92.9%) | [59.0%, 100.0%] | 12/14 (85.7%) | [42.1%, 99.6%] | 6.9% |
| insertion | 14 | 7 | ±0.60 s | 13/14 (92.9%) | [59.0%, 100.0%] | 12/14 (85.7%) | [42.1%, 99.6%] | 13.3% |
| duplication | 7 | 7 | ±0.15 s | 5/7 (71.4%) | [29.0%, 96.3%] | 3/7 (42.9%) | [9.9%, 81.6%] | 3.7% |
| **duplication** | 7 | 7 | **±0.30 s** | 6/7 (85.7%) | [42.1%, 99.6%] | 3/7 (42.9%) | [9.9%, 81.6%] | 6.9% |
| duplication | 7 | 7 | ±0.60 s | 6/7 (85.7%) | [42.1%, 99.6%] | 3/7 (42.9%) | [9.9%, 81.6%] | 13.5% |
| reversal_segment | 14 | 7 | ±0.15 s | 14/14 (100.0%) | [59.0%, 100.0%] | N/A (loc only) | N/A | 4.6% |
| **reversal_segment** | 14 | 7 | **±0.30 s** | 14/14 (100.0%) | [59.0%, 100.0%] | N/A (loc only) | N/A | 9.1% |
| reversal_segment | 14 | 7 | ±0.60 s | 14/14 (100.0%) | [59.0%, 100.0%] | N/A (loc only) | N/A | 18.3% |

### Extra Events on Edited Clips (at primary tolerance `±0.30 s`)

| Family | Clips Evaluated | Total Extra Events | Extra Events / Video |
| :--- | :---: | :---: | :---: |
| `deletion` | 6 | 3 | **0.50** |
| `insertion` | 7 | 6 | **0.86** |
| `duplication` | 7 | 7 | **1.00** |
| `reversal_segment` | 7 | 4 | **0.57** |

## 2. Event Type Confusion Matrix (at primary tolerance `±0.30 s`)

Shows system classification outcomes for each labelled ground truth edit type:

| Labelled Edit Type | `deletion` | `scene_cut` | `insertion` | `duplication` | `frame_drop` | `missed` | Total Junctions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **deletion** | 2 | 3 | 2 | 0 | 0 | 0 | **7** |
| **insertion** | 0 | 0 | 13 | 0 | 0 | 1 | **14** |
| **duplication** | 1 | 0 | 2 | 3 | 0 | 1 | **7** |
| **reversal_segment** | 8 | 4 | 2 | 0 | 0 | 0 | **14** |

## 3. False Alarm Rates on Negative Groups (Invariance Testing)

Videos in these negative groups contain whole-clip transformations without temporal edit junctions:

| Negative Group | Description | Videos | Clean Videos (0 events) | Videos with FA (>=1) | Total FA Events | Events / Video |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `natural_lighting_change` | Natural lighting step / exposure changes | 3 | 0/3 (0.0%) | 3 | 9 | **3.00** |
| `blur_whole_clip` | Whole-clip Gaussian spatial blur | 3 | 2/3 (66.7%) | 1 | 3 | **1.00** |
| `reversal_whole` | Whole-clip time-reversal | 5 | 3/5 (60.0%) | 2 | 5 | **1.00** |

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
| `blurred_clip_01.mp4` | 15.00s | 13.03s | **52.14s** | **FAIL** | 2.15s | 5.65s | 3.13s | 2.09s |
| `blurred_clip_02.mp4` | 15.00s | 8.79s | **35.17s** | **FAIL** | 1.68s | 5.27s | 0.08s | 1.74s |
| `blurred_clip_03.mp4` | 15.00s | 8.89s | **35.56s** | **FAIL** | 1.83s | 5.18s | 0.06s | 1.82s |
| `center_reverse_clip_03.mov` | 15.00s | 7.50s | **30.02s** | **FAIL** | 1.12s | 5.32s | 0.07s | 0.98s |
| `center_reverse_clip_09.mov` | 15.00s | 6.55s | **26.19s** | **PASS** | 1.15s | 4.43s | 0.06s | 0.89s |
| `center_reverse_clip_10.mov` | 15.00s | 8.18s | **32.72s** | **FAIL** | 1.18s | 5.72s | 0.07s | 1.21s |
| `center_reverse_clip_12.mov` | 15.00s | 7.83s | **31.33s** | **FAIL** | 1.19s | 5.40s | 0.06s | 1.17s |
| `center_reverse_clip_15.mov` | 15.00s | 8.31s | **33.24s** | **FAIL** | 1.31s | 5.85s | 0.07s | 1.06s |
| `center_reverse_clip_17.mov` | 15.00s | 8.70s | **34.80s** | **FAIL** | 1.31s | 5.93s | 0.08s | 1.35s |
| `center_reverse_clip_18.mov` | 15.00s | 7.07s | **28.28s** | **PASS** | 0.53s | 5.86s | 0.06s | 0.61s |
| `deletion_clip_02.mov` | 15.00s | 4.68s | **18.72s** | **PASS** | 0.70s | 3.30s | 0.06s | 0.61s |
| `deletion_clip_03.mov` | 15.00s | 6.76s | **27.03s** | **PASS** | 1.09s | 4.61s | 0.06s | 1.00s |
| `deletion_clip_05.mov` | 15.00s | 6.60s | **26.39s** | **PASS** | 0.97s | 4.66s | 0.06s | 0.90s |
| `deletion_clip_07.mov` | 15.00s | 7.40s | **29.61s** | **PASS** | 1.30s | 4.99s | 0.06s | 1.04s |
| `deletion_clip_09.mov` | 15.00s | 5.64s | **22.57s** | **PASS** | 0.87s | 3.90s | 0.07s | 0.80s |
| `deletion_clip_17.mov` | 15.00s | 7.87s | **31.48s** | **FAIL** | 1.35s | 5.44s | 0.08s | 0.98s |
| `deletion_clip_17_b.mov` | 15.00s | 7.91s | **31.66s** | **FAIL** | 1.42s | 5.40s | 0.07s | 1.00s |
| `dimmed_clip_01.mov` | 15.00s | 13.28s | **53.11s** | **FAIL** | 3.43s | 5.78s | 0.07s | 3.98s |
| `dimmed_clip_02.mov` | 15.00s | 11.77s | **47.09s** | **FAIL** | 3.15s | 5.30s | 0.07s | 3.23s |
| `dimmed_clip_03.mov` | 15.00s | 11.72s | **46.89s** | **FAIL** | 2.97s | 5.42s | 0.07s | 3.25s |
| `duplication_clip_01.mov` | 15.00s | 5.58s | **22.32s** | **PASS** | 0.75s | 3.87s | 0.09s | 0.85s |
| `duplication_clip_04.mov` | 15.00s | 8.60s | **34.42s** | **FAIL** | 1.38s | 5.96s | 0.06s | 1.20s |
| `duplication_clip_07.mov` | 15.00s | 9.05s | **36.21s** | **FAIL** | 1.42s | 6.05s | 0.06s | 1.51s |
| `duplication_clip_08.mov` | 15.00s | 7.42s | **29.68s** | **PASS** | 1.10s | 5.09s | 0.11s | 1.10s |
| `duplication_clip_15.mov` | 15.00s | 9.89s | **39.55s** | **FAIL** | 1.44s | 7.00s | 0.07s | 1.37s |
| `duplication_clip_17.mov` | 15.00s | 10.23s | **40.92s** | **FAIL** | 1.51s | 7.38s | 0.08s | 1.23s |
| `duplication_clip_19.mov` | 15.00s | 7.61s | **30.44s** | **FAIL** | 0.66s | 6.20s | 0.10s | 0.64s |
| `insertion_clip_05.mov` | 15.00s | 8.55s | **34.19s** | **FAIL** | 1.25s | 5.83s | 0.06s | 1.40s |
| `insertion_clip_07.mov` | 15.00s | 8.98s | **35.92s** | **FAIL** | 1.33s | 6.27s | 0.06s | 1.31s |
| `insertion_clip_08.mov` | 15.00s | 7.12s | **28.50s** | **PASS** | 1.05s | 4.97s | 0.06s | 1.02s |
| `insertion_clip_12.mov` | 15.00s | 9.02s | **36.09s** | **FAIL** | 1.36s | 6.39s | 0.06s | 1.20s |
| `insertion_clip_16.mov` | 15.00s | 7.85s | **31.41s** | **FAIL** | 1.34s | 5.30s | 0.06s | 1.14s |
| `insertion_clip_17.mov` | 15.00s | 9.99s | **39.96s** | **FAIL** | 1.45s | 7.05s | 0.10s | 1.35s |
| `insertion_clip_18.mov` | 15.00s | 7.70s | **30.79s** | **FAIL** | 0.68s | 6.30s | 0.06s | 0.65s |
| `reversion_clip_12.mov` | 15.00s | 8.62s | **34.48s** | **FAIL** | 1.27s | 6.19s | 0.06s | 1.10s |
| `reversion_clip_13.mov` | 15.00s | 9.64s | **38.56s** | **FAIL** | 1.42s | 6.80s | 0.08s | 1.32s |
| `reversion_clip_15.mov` | 15.00s | 9.90s | **39.59s** | **FAIL** | 1.38s | 6.92s | 0.09s | 1.50s |
| `reversion_clip_17.mov` | 15.00s | 12.68s | **50.74s** | **FAIL** | 1.84s | 8.81s | 0.10s | 1.90s |
| `reversion_clip_18.mov` | 15.00s | 9.13s | **36.51s** | **FAIL** | 1.05s | 7.25s | 0.07s | 0.74s |

- **Median Execution Time**: `8.55 s`
- **Median Time per Minute of Video**: `34.19 s / min` (NFR-02 Target: `< 30 s / min`)

## 7. Limitations

1. **Labels Inferred by Agent**: Ground truth labels were inferred algorithmically by an agent and have not yet been manually verified by the dataset author (pending partner confirmation).
2. **Synthetic FFmpeg Scripts**: Edits were generated using programmatic ffmpeg scripts produced by one person using a single encoder, which may not capture full human editing variability.
3. **Clip Durations**: Clips are relatively short (~15 s), limiting long-range temporal context and multi-scale cadence validation.
4. **Sample Size & Scene Sharing**: Sample sizes per edit family are modest ($N=6\text{--}7$ per family), and source scenes are shared across multiple edit families, meaning scenes are not statistically independent across families.
5. **Zero Tuning on V4**: V4 real edits data was strictly held out and not used for any feature tuning, model training, threshold calibration, or hyperparameter selection.
