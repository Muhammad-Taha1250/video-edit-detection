# Model Card: VideoGuard Two-Stage Temporal Tamper Detector (`v5_twostage` + `v6` Decision Rules)

**Model Version:** `5.0.0` (`MODEL_SET=v5_twostage`, Default Operating Point: `balanced`, Decision Layer: `DECISION_VERSION=v6` [default; legacy `v5` preserved via `DECISION_VERSION=v5`])  
**Frozen Artifacts (unchanged):** [rf_candidate_model.pkl](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/models/v5_two_stage/rf_candidate_model.pkl) (12.61 MB), [thresholds.json](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/models/v5_two_stage/thresholds.json) (155 B), [cut_detector.joblib](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/models/v5_two_stage/cut_detector.joblib) (7.14 MB), [framedrop_detector.joblib](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/models/v5_two_stage/framedrop_detector.joblib) (8.44 MB)  
**Decision Code:** [decision_v6.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/decision_v6.py) (frozen RF weights and class thresholds were **not** retrained or modified)

---

## 1. Intended Use & Scope
VideoGuard (`v5_twostage`) detects and localizes temporal inter-frame video tampering in MP4/MOV/AVI clips up to 60 seconds (demo deployment cap):
- **Supported edit classes:** `scene_cut` (splice/hard cut), `insertion` (foreign segment inserted with entry + exit), `duplication` (frame sequence copy-move/repeat), `deletion` (same-scene segment removal), and `frame_drop` (single/periodic/burst dropped frames).
- **Uncertainty fallback:** Tampered detections initially classified as `frame_drop` with probability $< 0.50$ are surfaced as `edit_type = "possible_edit"` (type uncertain) with their localized frame range and `reliability = "low"`, preventing over-confident mislabeling of subtle cadence or GOP spikes.
- **Out of scope:** Spatial deepfakes/inpainting without temporal discontinuities, audio-only edits, clips $> 60$ s in the demo configuration, or frame-rate converted low-motion surveillance/tripod feeds where native motion jumps fall below Stage 1 triggers.

---

## 2. Training & Evaluation Dataset
- **Reconciled Corpus:** **1,807 unique videos** (`1,617` active feature-cached videos evaluated across 5 folds) drawn from **73 scenes** (`71` unique `source_id`s in [full_dataset_manifest.csv](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/dataset/full_dataset_manifest.csv) + `2` unused raw handheld clips `src_06.MOV`, `src_07.MOV`).
- **Cross-Validation:** **5-fold CV grouped strictly by source scene**, ensuring synthetic edits derived from a scene always stay in that source scene's fold (zero scene leakage).
- **Class Breakdown (1,617 evaluated videos):**
  - `authentic` (clean): `740` (`710` real `htvd_disk`, `15` synthetic `htvd_master`, `15` synthetic `external` moving camera)
  - `insertion`: `199`
  - `duplication`: `180`
  - `frame_drop`: `180`
  - `deletion`: `168`
  - `scene_cut`: `150`
- **Source Quality Note:** Read-only scanning identified 2 sources (`px_01.mp4` in Fold 0, `px_22.mp4` in Fold 4) containing native 24→30 fps telecine duplicates every 5th frame (`1 mod 5`, 20.1% duplicate rate, 100% period-5 regularity), affecting `33 / 510` synthetic clips (`12 frame_drop`, `6 deletion`, `6 scene_cut`, `3 duplication`, `3 insertion`, `3 authentic`).
- **Partner Real Edits (Development Evidence):** `31` unique in-scope partner clips (`17` deletions, `7` duplications, `7` insertions; earlier `32`-row tables double-counted `deletion_clip_07.mov`). Partner clips **A (`insertion_clip_16.mov`)** and **C (`duplication_clip_08.mov`)** directly informed rules **R2/R3** (and R1) and are strictly **development evidence** (never held-out test claims). All `v6` rule thresholds and acceptance tests were calibrated and verified strictly out-of-fold on the 1,617-video CV corpus.
- **External Benchmark:** VIFFD (`10` testing files) was strictly quarantined from training and run once post-freeze.

---

## 3. Method Architecture
1. **Streaming Preprocessing:** Video is decoded and downscaled to `640x360` at normalized `30 fps` one frame at a time via an FFmpeg `rawvideo` pipe (keeping peak RSS at `205.14 MB` for a 60 s 1080p upload).
2. **Stage 1 (Candidate Proposal):** Computes 27 temporal appearance/motion/lagged-pHash features per frame pair ([features_v2.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/features_v2.py)) and runs non-oracle triggers ([two_stage_v5.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/two_stage_v5.py)): Stage 1 RF cut detector with dynamic GOP-phase confirmation, perceptual hash peaks (`pHash >= 12`), sequence-contrast duplication lag-run trigger, and cadence `prob_fd >= 0.25` trigger, pruned with 6-frame NMS.
3. **Stage 2 & `v6` Decision Rules ([decision_v6.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/decision_v6.py)):** Extracts 30 cross-junction, local-baseline ratio, motion-continuity residual, autocorrelation cadence, and lagged-similarity features per candidate, scored by the frozen balanced Random Forest (`150` trees, `max_depth=16`). `v6` adds three post-processing rules (all passing 5-fold OOF acceptance with clean FA $\le 6.5\%$ and no class dropping $> 3$ pts) plus honest clean reporting:
   - **R1 (Strongest-Evidence NMS):** Within each 6-frame cluster, keeps the strongest evidence candidate (`#triggers + min(max(z,0),50)/14 + min(pHash,40)/12`) instead of the earliest.
   - **R2 (Insertion Return-Match):** If two hard-cut candidates (`pHash >= 16`) lie 5–150 frames apart and `Hamming(pHash(before entry), pHash(after exit)) <= 6`, emits one `insertion` event spanning `[entry, exit]`.
     - *How chosen & which videos:* Rule concept was motivated by partner clip **A (`insertion_clip_16.mov`)** (development evidence). The distance threshold **`d <= 6`** was selected **strictly on the 1,617-video 5-fold OOF corpus** (nested max-F1 of `insertion` vs all other classes over the 4 training folds per outer fold; all 5 folds independently selected `t = 6`; partner clips were **never** used to pick `d <= 6`). Structural constants `HARD_CUT_PHASH = 16` and gap `5..150` were fixed prior to OOF evaluation.
   - **R3 (Duplication Lag-Run):** Detects continuous lagged-similarity runs (`R3_MIN_RUN = 24` frames, `R3_CONTRAST = 0.4 * bg_phash`, `lag in [16, 150]`, `R3_LAG_TOL = ±2` around running median lag) to emit `duplication` with exact `[paste_start, paste_end]`.
     - *How chosen & which videos:* Rule concept and `±2` lag tolerance were motivated by diagnosing partner clip **C (`duplication_clip_08.mov`)** (development evidence), where ±2 lag jitter broke Stage 1's `±1` run counter. The constants (`24` frames = 0.8 s, `±2` tolerance, plus `0.4` contrast and `lag >= 16` reused from Stage 1) were hand-specified engineering thresholds—**not** grid-searched on partner clips or OOF—and then verified once on the 1,617-video 5-fold OOF acceptance test (`7/7` true duplications, `0` clean false alarms, passing R5).
   - **R4 (Honest Clean Output):** When no edit exceeds threshold, returns `confidence: null`, `reliability: "n/a"`, and `"No edit found at the current sensitivity"` across JSON, Web UI, and PDF.
4. **Operating Points & Reliability Tagging:**
   - Thresholds calibrated via nested inner CV on training folds only.
   - `reliability` rule: **`"n/a"`** for clean/no-edit results; **`low` whenever `confidence < 0.50`**; otherwise follows the class-based OOF precision map at `balanced` mode (`v6` OOF precision): `scene_cut` (`high`, **100.0%**), `insertion` (`high`, **77.3%**), `duplication` (`medium`, **96.9%**), `deletion` (`low`, **55.9%**), `frame_drop` / `possible_edit` (`low`, **36.0%**).

---

## 4. Performance (5-Fold Out-of-Fold, Nested Thresholds)

All metrics below use strictly **out-of-fold** predictions and **nested training-fold** thresholds across `1,617` videos (`740` authentic, `877` tampered).

### Operating Point Summary
| Operating Point | Clean False Alarms ($N=740$) | Flagged as Edited ($N=877$) | Exact Type Correct ($N=877$) | Binary Video ROC/AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Strict** ($\le 1\%$ target) | **1.08%** (8/740) | 53.7% (471/877) | 46.5% (408/877) | 0.9026 |
| **Balanced (`v5` Baseline, $\le 5\%$ target)** | **5.54%** (41/740) | **67.7%** (594/877) | **53.9%** (473/877) | 0.9026 |
| **Balanced (`v6` Demo Default, R1+R2+R3)** | **5.68%** (42/740) | **69.6%** (610/877) | **58.3%** (511/877) | — (decision rules) |
| **Sensitive** ($\le 10\%$ target) | **10.68%** (79/740) | 73.0% (640/877) | 56.9% (499/877) | 0.9026 |

### Per-Class Type-Correct Results with Counts
| True Class | $N$ | Strict: Flagged / Type-Correct | **Balanced (Default): Flagged / Type-Correct** | Sensitive: Flagged / Type-Correct | Reliability |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`scene_cut`** | 150 | 89.3% (134) / **82.7%** (124) | 96.0% (144) / **87.3%** (131) | 98.0% (147) / **87.3%** (131) | `high` |
| **`insertion`** | 199 | 93.0% (185) / **78.9%** (157) | 97.0% (193) / **80.9%** (161) | 97.0% (193) / **80.9%** (161) | `high` |
| **`duplication`** | 180 | 58.3% (105) / **55.6%** (100) | 73.9% (133) / **63.9%** (115) | 81.1% (146) / **68.9%** (124) | `medium` |
| **`deletion`** | 168 | 17.3% (29) / **7.7%** (13) | 51.2% (86) / **20.2%** (34) | 58.3% (98) / **21.4%** (36) | `low` |
| **`frame_drop`** | 180 | 10.0% (18) / **7.8%** (14) | 21.1% (38) / **17.8%** (32) | 31.1% (56) / **26.1%** (47) | `low` |

### `v6` Demo Decision Rules (Balanced 5-Fold OOF, $N=1,617$) vs `v5` Baseline
| True Class | $N$ | `v5` Recall / Precision | **`v6` Recall / Precision** | `v6` vs `v5` Recall |
| :--- | :---: | :---: | :---: | :---: |
| **`authentic`** | 740 | 94.5% (699) / 71.2% | **94.3%** (698) / **72.3%** | -0.2 pt (FA 5.54% $\to$ 5.68%) |
| **`scene_cut`** | 150 | 87.3% (131) / 92.3% | **92.7%** (139) / **100.0%** | **+5.4 pt** |
| **`insertion`** | 199 | 80.9% (161) / 75.6% | **92.5%** (184) / **77.3%** | **+11.6 pt** |
| **`duplication`** | 180 | 63.9% (115) / 88.5% | **68.3%** (123) / **96.9%** | **+4.4 pt** |
| **`deletion`** | 168 | 20.2% (34) / 55.7% | **19.6%** (33) / **55.9%** | -0.6 pt |
| **`frame_drop`** | 180 | 17.8% (32) / 36.0% | **17.8%** (32) / **36.0%** | 0.0 pt |

- **`v6` non-insertion videos predicted as `insertion` (54 total):** `deletion`: 28, `duplication`: 14, `scene_cut`: 11, `authentic`: 1, `frame_drop`: 0.
- **`v6` Clean False Alarms by Domain & CRF (42/740 = 5.68%):**
  - By Domain: Real HTVD clean (`htvd_disk`): **5.21%** (37/710); Synthetic HTVD master (`htvd_master`): **13.33%** (2/15); Synthetic moving-camera (`external`): **20.00%** (3/15, unreliable tiny $n=15$).
  - By CRF: CRF 28: **2.77%** (9/325); CRF 34: **3.51%** (6/171); CRF 40: **11.07%** (27/244).
- **`v6` `deletion` & `frame_drop` Any-Edit Flag vs Right Type:**
  - `strict` (FA 1.08%, 8/740): `deletion` **30/168 (17.9%)** any flag vs **14/168 (8.3%)** right type; `frame_drop` **19/180 (10.6%)** any flag vs **15/180 (8.3%)** right type.
  - `balanced` (FA 5.68%, 42/740): `deletion` **87/168 (51.8%)** any flag vs **33/168 (19.6%)** right type; `frame_drop` **38/180 (21.1%)** any flag vs **32/180 (17.8%)** right type.
- **Partner Clips (Development Evidence Only, NOT Held-Out, $N=31$ unique):** Exact-type `7/31 -> 13/31` (`insertion 1/7 -> 6/7`, `duplication 4/7 -> 5/7`, `deletion 2/17 -> 2/17`; type+loc `5/31 -> 12/31`). Partner clips A and C informed rules **R2/R3** (development evidence).

### Honest Clean False-Alarm Breakdown by Fold & Domain (`v5` Balanced)
- **By Fold:** Fold 0: **9.74%** (15/154), Fold 1: **1.18%** (2/169), Fold 2: **7.86%** (11/140), Fold 3: **5.59%** (8/143), Fold 4: **3.73%** (5/134) $\rightarrow$ **5.54% (41/740) overall**.
- **By Domain (Balanced):**
  - Real HTVD tripod clean (`htvd_disk`, $n=710$): **5.07%** (36/710)
  - Synthetic HTVD master clean (`htvd_master`, $n=15$): **13.33%** (2/15) — small sample
  - Moving-camera external clean (`external`, $n=15$): **20.00%** (3/15) — **UNRELIABLE ESTIMATE** (tiny $n=15$ sample size and elevated motion/telecine sensitivity)

### Additional Verification Highlights
- **150-Video Out-of-Fold Robustness (Random GOP, Preset, CRF 23–40, 3 Resolutions, 30% Double Re-Encode):** Exact type accuracy **57.3%** (86/150) before vs **58.7%** (88/150) after re-export; Clean FA **13.3%** (4/30) before vs **10.0%** (3/30) after.
- **Stage 2 1D-CNN Comparison:** Initial CNN AUC collapsed (0.45–0.50) due to unscaled input ratios spanning up to $8.81 \times 10^7$ and 6-epoch training. After proper per-fold `StandardScaler`, clipping, `sqrt`-weighted loss, and early stopping, Fixed 1D-CNN reached **0.8610** binary video AUC (`0.9699` scene_cut, `0.9610` insertion, `0.8648` deletion candidate AUC), vs Stage 2 RF **0.9026** binary video AUC.
- **External VIFFD Test Split (One-Time Post-Freeze Run, 10 Files):** `original/authentic` **2/2** correct (`0/2` FA); `duplication` **0/4** (25 fps tripod low-motion clips missed under 30 fps resampling); `insertion` ($n=0$); `deletion` ($n=0$); `unknown` Canon clips ($n=4$, predicted `authentic`).
- **Deployment Footprint:** `60 s` 1080p streaming inference completed in `112.17 s` with **`205.14 MB` peak RSS** (`< 400 MB`), zero `torch` runtime dependency, total frozen model payload `28.19 MB`.

---

## 5. Model Comparison (RF vs. Fixed 1D-CNN vs. Baselines)

### Stage 2 1D-CNN Scaling Bug & Diagnostic Fix
- **Why the original 1D-CNN collapsed (`0.45–0.50` AUC):** Label alignment (`not_edit: 6,864`, `insertion: 492`, `duplication: 289`, `deletion: 202`, `scene_cut: 184`, `frame_drop: 170`) and NaN/Inf counts (`0`) were valid, **but raw `X_vec` ratio features (`mad_ratio`, `phash_ratio`) ranged from `-11.92` to `88,097,104.0` (`std` ratio $3.3 \times 10^7$)** without input normalization and trained for only 6 epochs, causing gradient saturation.
- **After fixing preprocessing & training** (`StandardScaler` fitted strictly on training folds, `[-10, 10]` clipping, per-channel sequence scaling, `sqrt`-tempered class weights, `AdamW` + cosine decay, and source-grouped early stopping over 9–12 epochs):

| Model (5-Fold OOF) | `scene_cut` Cand / Vid AUC | `insertion` Cand / Vid AUC | `duplication` Cand / Vid AUC | `deletion` Cand / Vid AUC | `frame_drop` Cand / Vid AUC | Binary Video AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Old Unscaled 1D-CNN** | 0.7502 / 0.7192 | 0.8063 / 0.8304 | 0.5777 / 0.6209 | 0.4545 / 0.4953 | 0.4967 / 0.4773 | **0.6275** |
| **Fixed Scaled 1D-CNN** | 0.9699 / 0.9602 | **0.9610** / 0.9715 | 0.8649 / 0.9181 | 0.8648 / 0.7555 | 0.7566 / 0.5974 | **0.8610** |
| **Scaled Tabular MLP** | 0.9526 / 0.9451 | 0.9355 / 0.9665 | 0.8636 / 0.9109 | 0.8490 / 0.7580 | 0.7956 / 0.6174 | **0.8565** |
| **Frozen Stage 2 RF** | **0.9904** / **0.9880** | 0.9589 / **0.9716** | **0.9464** / **0.9501** | **0.9137** / **0.8205** | **0.9104** / **0.7242** | **0.9026** |

- **Interpretation:** CNNs are **not** inherently worse on this task—properly scaled 1D-CNN reaches **0.8610** binary video AUC (`0.9610` insertion candidate AUC). Stage 2 RF (`0.9026` binary AUC) was frozen for production because tree splits retain a margin on small-N rare classes (`frame_drop`, `deletion`) and deploy on CPU without PyTorch.
- **Window RF vs. Two-Stage RF (at matched $\le 5\%$ clean FA):** Window RF detected **28.4%** (`249/877`) of tampered videos vs **68.1%** (`597/877`) for Two-Stage RF (nested OOF: **67.7%** at `5.54%` clean FA). Legacy `final_v3` (`51.3%` acc, `19.2%` clean FA) and `final_real` (`34.1%` acc, `56.2%` clean FA) both collapsed on deletions (`0.6%–1.8%`) and scene cuts (`0.0%`).

---

## 6. External Validation & Demo Set Clarification

### External Validation: VIFFD Testing Data (`n=10`, One-Time Post-Freeze Run)
Evaluated once with the frozen `balanced` model on `/Users/tahasmacbook/fyp_data/external/viffd/Testing Data` ([viffd_frozen_eval_results.json](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/training_viffd/viffd_frozen_eval_results.json)):
- **`duplication` (`n=4`):** **`0/4` flagged (`0/4` type-correct)**. All 4 clips are `25 fps` low-motion static tripod videos (`1.81–2.75` MAD paste jumps) that fall below Stage 1 triggers after `25 -> 30 fps` resampling inserts periodic frame duplicates.
- **`original/authentic` (`n=2`):** **`2/2` correct (`0/2` false alarms)**.
- **`insertion` (`n=0`), `deletion` (`n=0`):** Zero labeled clips exist in VIFFD Testing Data.
- **`unknown` (`n=4` Canon clips):** Unlabeled in VIFFD; all 4 predicted `authentic`.
- **VIFFD Split Leakage Warning:** VIFFD's own train/test split leaks **2 clips internally** (`anwar walk 2.avi` and `baby 3.avi` are 100% pixel-identical across VIFFD Training Data and Testing Data, differing only in container/XMP metadata). Our frozen model was never trained on any VIFFD clip.

### Live `/analyze` Demo Set Clarification (14 Clips)
- **12 dataset demo clips (`9/12` binary verdict, `8/12` exact type):** These 12 clips come from **sources the all-fold production model was trained on (NOT held-out)**. They verify end-to-end Flask/UI integration (`possible_edit` fallback, `reliability`, `threshold_mode`) and must **not** be cited as unseen generalization metrics.
- **2 unseen real camera clips (`src_06.MOV`, `src_07.MOV`):** Only `src_06.MOV` and `src_07.MOV` are unseen as `source_id` (used only as short `donor_id` insertion snippets, never as full training scenes), and **both are clean/authentic** (`2/2` predicted `authentic`).
- **Other evidence:** `32` in-scope partner real-edit clips are strictly **development evidence**; `150`-video OOF robustness re-export accuracy went from **57.3%** (`86/150`) to **58.7%** (`88/150`), Clean FA **13.3%** (`4/30`) to **10.0%** (`3/30`).

---

## 7. Limitations (Plain English)
1. **Weak `deletion` type accuracy (20.2% exact type at Balanced):** While the detector flags **51.2%** (86/168) of deletions as edited, short same-scene deletions resemble normal camera motion or small jumps, so many are misclassified as `insertion` (28/168) or `frame_drop` (21/168).
2. **Weak `frame_drop` detection and precision (17.8% exact type, 36.0% precision):** Subtle 1–2 frame drops look very similar to H.264 GOP=16 keyframe spikes (`mod 16 == 15` accounted for 72/89 `frame_drop` predictions). Low-confidence `frame_drop` predictions ($< 0.50$) are therefore mapped to `possible_edit` (`low` reliability).
3. **Tripod-heavy training distribution:** `95.9%` (`710/740`) of clean evaluation videos are static-camera HTVD disk clips. Handheld moving-camera clean validation rests on only $n=15$ clips (`20.0%` FA), which is too small to guarantee low false alarms on arbitrary handheld footage.
4. **Small partner real-edit validation set:** The `32` in-scope partner real-edit clips are treated strictly as **development evidence**, not a statistically powered field benchmark.
5. **Telecine & frame-rate conversion sensitivity:** Source clips with 24→30 fps pulldown duplicates (`px_01.mp4`, `px_22.mp4`) or 25 fps feeds resampled to 30 fps (such as VIFFD `25 fps` copy-move clips) inject artificial duplicate frames that confuse cadence and lag-run triggers.
