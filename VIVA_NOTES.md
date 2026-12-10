# Viva & Defense Notes: VideoGuard Temporal Edit Detection (`v5_twostage` + `v6` Decision Rules)

This document explains the VideoGuard `v5_twostage` + `v6` decision-rule architecture, evaluation methodology, and honest limitations in plain English, followed by 10 likely examiner questions and evidence-backed answers.

---

## 1. End-to-End Pipeline Walkthrough
1. **Upload & Guardrails ([app.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/service/app.py)):** Accepts a video up to `500 MB` and `60 s` (demo cap; HTTP 400 if exceeded), normalizes `threshold_mode` (`strict`, `balanced` [default], `sensitive`), and starts a background job.
2. **Streaming Decode & Downscale ([features_v2.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/features_v2.py)):** FFmpeg decodes and scales frames on the fly to `640x360` at `30 fps`, piping one frame at a time into Python. We keep only two frame states in memory at once, reducing peak RAM on a 60 s 1080p video to **205.14 MB** with zero `torch` dependency in production.
3. **27 Frame-Pair Features:** For every consecutive pair `(t, t+1)`, we extract 7 raw cues (HSV histogram diff, SSIM distance, pixel MAD, Canny edge diff, perceptual hash distance, Farneback optical flow magnitude, ORB match ratio), 7 local rolling-median context ratios, 7 per-video robust z-scores, 3 long-window step features, and 3 lagged pHash self-similarity features (best match in `[t-200, t-10]`, lag, and consecutive run length).
4. **Stage 1 — Candidate Proposal ([two_stage_v5.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/two_stage_v5.py)):** Proposes candidate edit frame indices using 4 non-oracle triggers: Stage 1 RF cut detector + dynamic GOP-phase confirmation, pHash jump peaks (`>= 12`), sequence-contrast duplication lag-runs, and cadence `prob_fd >= 0.25` peaks, pruned by 6-frame non-maximum suppression (`~5` candidates/video).
5. **Stage 2 — Candidate Classification & Pair Scoring:** For each candidate, computes 30 junction-level features (appearance jump, local baseline ratio, pre/post optical-flow continuity residual, cadence autocorrelation, and lag-run neighborhood) and classifies into `{not_edit, deletion, duplication, insertion, scene_cut, frame_drop}` via a balanced Random Forest. Candidate pairs `(e, x)` separated by 5–150 frames are additionally scored as `insertion` entry/exit spans.
6. **v6 Decision Rules & Honest Clean Labels ([decision_v6.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/decision_v6.py)):** Without altering the frozen Stage 1/Stage 2 RF weights or thresholds, `v6` (default `DECISION_VERSION=v6`, legacy `v5` preserved via `DECISION_VERSION=v5`) upgrades post-processing with three OOF-validated rules: **R1** strongest-evidence 6-frame NMS (instead of earliest), **R2** insertion return-match (`Hamming(pHash(before entry), pHash(after exit)) <= 6`, threshold `t = 6` chosen identically across all 5 nested OOF folds), and **R3** lagged-similarity duplication run (`len >= 24`, `|lag - median| <= 2`). For clean videos, **R4** removes fake `confidence: 1.0 / reliability: high` and returns `confidence: null`, `reliability: "n/a"`, `"No edit found at the current sensitivity"`. Uncertain `frame_drop` detections (`confidence < 0.50`) are relabeled as `"possible_edit"` (`reliability: "low"`).
   - **Rule-Design Provenance & Threshold Selection (Development Evidence vs. OOF):**
     - **R2 (`d <= 6`):** The return-match rule was motivated by partner clip **A (`insertion_clip_16.mov`)** (development evidence), but the threshold **`d <= 6`** was selected **strictly on the 1,617-video 5-fold OOF corpus** (nested max-F1 of `insertion` vs rest on the 4 training folds; all 5 folds chose `t = 6`; partner clips were never used to set `t`). `HARD_CUT_PHASH = 16` and gap `5..150` were fixed beforehand.
     - **R3 (`min_run = 24`, `lag_tol = ±2`, `contrast = 0.4`, `lag ∈ [16, 150]`):** The rule and `±2` lag tolerance were motivated by diagnosing partner clip **C (`duplication_clip_08.mov`)** (development evidence), where ±2 lag jitter broke Stage 1's `±1` lag-run counter. The constants (`24` frames, `±2` tolerance; `0.4` contrast and `lag >= 16` reused from Stage 1) were fixed engineering choices—not tuned by grid search on partner or OOF clips—and verified once on the 1,617-video OOF acceptance test (`7/7` true duplications, `0` FA).
     - Partner clips (`31` unique in-scope clips: `7/31 -> 13/31` exact-type, `5/31 -> 12/31` type+loc) are strictly **development evidence** (NOT held-out). All acceptance claims rest on the 1,617-video 5-fold OOF corpus: **Clean FA `5.54% -> 5.68%` (42/740; CRF 28: 2.77%, CRF 34: 3.51%, CRF 40: 11.07%)**, **Flagged `67.7% -> 69.6%`**, **Exact Type `53.9% -> 58.3%`** (`scene_cut 87.3% -> 92.7%` [100.0% P], `insertion 80.9% -> 92.5%` [77.3% P], `duplication 63.9% -> 68.3%` [96.9% P], `deletion 20.2% -> 19.6%` [55.9% P], `frame_drop 17.8% -> 17.8%` [36.0% P]).

---

## 2. Why Two Stages Beat Single-Stage Sliding Windows
- **Class imbalance & needle-in-a-haystack problem:** In a 200-frame video, an edit junction occupies only 1–2 frames (`< 1%` of windows). A single-stage sliding-window classifier (`final_v3`, `final_real`) evaluates ~200 windows per video and gets overwhelmed by false positives (`19.2%` and `56.2%` clean FA on our 1,617-video benchmark) while collapsing on deletions (`0.6%–1.8%`) and scene cuts (`0.0%`).
- **Missing cross-junction semantics:** A single-frame jump looks similar for scene cuts, deletions, and insertion boundaries. Stage 2 solves this by isolating ~5 candidate junctions per video and computing explicit cross-junction features (motion continuity before vs. after, lagged match contrast for duplication, and entry–exit pairing for insertion).
- **Measured gain:** At matched $\le 5\%$ clean FA, Two-Stage RF detects **68.1%** of tampered videos (nested OOF: **67.7%** at `5.54%` FA) versus **28.4%** for the single-stage Window RF.

---

## 3. Model Comparison: Random Forest vs. Fixed 1D-CNN
- **Initial scaling bug vs. real comparison:** Our first 1D-CNN run collapsed to chance (`0.45–0.50` candidate AUC on deletion/frame_drop) **not** because CNNs cannot learn this task, but because of an input preprocessing bug: raw `X_vec` ratio features (`mad_ratio`, `phash_ratio`) ranged from `-11.92` to **`88,097,104.0`** (`std` ratio $3.3 \times 10^7$) with no scaling, compounded by only 6 training epochs.
- **After fixing preprocessing & training** (`StandardScaler` fitted strictly on training folds, `[-10, 10]` clipping, `sqrt`-tempered class weights, `AdamW` + cosine schedule + early stopping):

| Model (5-Fold OOF) | `scene_cut` Cand / Vid AUC | `insertion` Cand / Vid AUC | `duplication` Cand / Vid AUC | `deletion` Cand / Vid AUC | `frame_drop` Cand / Vid AUC | Binary Video AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Old Unscaled 1D-CNN | 0.7502 / 0.7192 | 0.8063 / 0.8304 | 0.5777 / 0.6209 | 0.4545 / 0.4953 | 0.4967 / 0.4773 | 0.6275 |
| Fixed Scaled 1D-CNN | 0.9699 / 0.9602 | **0.9610** / 0.9715 | 0.8649 / 0.9181 | 0.8648 / 0.7555 | 0.7566 / 0.5974 | **0.8610** |
| Scaled Tabular MLP | 0.9526 / 0.9451 | 0.9355 / 0.9665 | 0.8636 / 0.9109 | 0.8490 / 0.7580 | 0.7956 / 0.6174 | 0.8565 |
| Frozen Stage 2 RF | **0.9904** / **0.9880** | 0.9589 / **0.9716** | **0.9464** / **0.9501** | **0.9137** / **0.8205** | **0.9104** / **0.7242** | **0.9026** |

- **Why we still froze RF (`0.9026` binary AUC):** On `~6,500` tabular candidate vectors per fold with mixed ratio/lag/autocorrelation features and rare classes (`170` frame drops, `202` deletions), tree splits handle skewed thresholds cleanly (`frame_drop` candidate AUC `0.9104` vs `0.7566`), execute in `< 1 ms` per video on CPU, and eliminate `PyTorch` from the production Docker container.

---

## 4. Source-Grouped K-Fold Cross-Validation
- **Why random clip/window splits leak:** Our corpus of **1,807 unique videos** comes from **73 scenes**. Each scene spawns multiple CRF encodes (`28, 34, 40`) and synthetic edit variants (`deletion`, `insertion`, `duplication`, `frame_drop`, `scene_cut`). A random split puts CRF 28 of scene A in train and CRF 34 of scene A in test—letting the model memorize scene background texture or camera shake.
- **Scene grouping + nested thresholds:** All variants of a scene share one fold (`0..4`). Decision thresholds are calibrated strictly inside the 4 training folds using inner CV, never peeking at the held-out fold. Thus our **5.54%** Balanced clean FA (ranging from `1.18%` to `9.74%` across folds) is an honest out-of-fold estimate.

---

## 5. Confusion Matrices & ROC/AUC Explained Simply
- **Binary Flagged vs. Type-Correct Accuracy:** "Flagged as edited" asks *did the system raise an alarm on a tampered video?* (67.7% at Balanced). "Type-correct" asks *did it also name the exact right edit class?* (53.9% at Balanced). We report the full 6×6 matrix so misclassifications (e.g., deletions flagged as insertions or `frame_drop`) are completely visible.
- **Candidate vs. Video vs. Binary ROC/AUC:**
  - *Candidate OvR AUC* measures whether Stage 2 separates a true edit junction (e.g., deletion) from non-edit candidates inside the same corpus (`0.91–0.99` for RF).
  - *Video OvR AUC* aggregates max probability per class to rank whole videos (`0.72–0.99`).
  - *Binary Video AUC* (`0.9026`) measures clean vs. any-tampering separation across all operating thresholds.

---

## 6. External Validation & Demo Set Scope
- **External Validation (VIFFD Testing Data, $n=10$):** Evaluated once with the frozen `balanced` model. On labeled copy-move `duplication` (`n=4`), it scored **`0/4` flagged (`0/4` type-correct)** because VIFFD's `25 fps` static tripod clips (`1.81–2.75` MAD paste jumps) get periodic frame duplicates injected during `25 -> 30 fps` resampling and stay below Stage 1 triggers. On `original/authentic` (`n=2`), it scored **`2/2` (`0/2` FA)**; `0` labeled `insertion`/`deletion` clips exist in VIFFD Testing Data, and `4` unlabeled Canon clips predicted `authentic`. Note that **VIFFD's own train/test split leaks 2 clips internally** (`anwar walk 2.avi` and `baby 3.avi` are pixel-identical in both splits), though our model never trained on VIFFD.
- **Demo Set Honesty (12 Dataset Clips + 2 Unseen Clean Clips):** The **12 dataset demo clips** (`9/12` binary verdict, `8/12` exact type) come from **sources the all-fold production model was trained on (NOT held-out)**—they exist solely to verify end-to-end API/UI operation. Only **`src_06.MOV` and `src_07.MOV`** are unseen as `source_id` (used only as short `donor_id` snippets), and **both are clean/authentic** (`2/2` authentic). All real generalization claims rest on 5-fold source-grouped OOF cross-validation.

---

## 7. Ten Likely Examiner Questions & Honest Answers

1. **Q: Why is overall exact-type recall 58.3% (`v6`; 53.9% `v5`) at Balanced mode instead of 90%+?**  
   **A:** Strong spatial/sequence edits perform very well under `v6` (`scene_cut` 92.7% R / 100.0% P, `insertion` 92.5% R / 77.3% P, `duplication` 68.3% R / 96.9% P), while subtle `deletion` (19.6% exact, 51.8% binary flagged) and `frame_drop` (17.8%) pull down the average. Earlier high numbers (`82%+` on `final_v3`) suffered from scene/format shortcuts and `19.2%` clean false alarms; once evaluated honestly with source-grouped folds and matched clean FA (`5.68%`), subtle deletions remain the hardest open problem.

2. **Q: Your candidate-level AUC for deletion is 0.91–0.98, so why is video-level deletion recall only 20.2%?**  
   **A:** Stage 1 proposes the true deletion junction cleanly, and RF ranks true deletions above random candidates (`0.9137` candidate OvR AUC; `0.9604` within-video AUC). However, subtle deletions receive calibrated probabilities around `0.20–0.30` and often overlap with `insertion` or `frame_drop` features, so at a `~0.25` threshold `82/168` are missed as authentic and `49/168` are flagged as `insertion`/`frame_drop`.

3. **Q: Why did you map low-confidence `frame_drop` outputs to `possible_edit`?**  
   **A:** In out-of-fold Balanced testing, `frame_drop` had only **36.0%** precision (`32/89`), with `30/89` coming from clean videos (especially at GOP=16 keyframe refreshes like `mod 16 == 15` / frame 79) and `21/89` from true deletions. Surfacing `possible_edit` with `reliability: "low"` prevents misleading a forensic analyst with a false specific label while still marking the suspicious timestamp.

4. **Q: Did you test fixing the GOP-phase mask on the cadence trigger (`Trigger 4`)?**  
   **A:** Yes (Item A). We implemented the mask and ran the full 5-fold pipeline (202.7 s). While `frame_drop` precision nudged from `36.0%` to `40.2%`, `deletion` dropped (`20.2% -> 15.5%`), `duplication` dropped (`63.9% -> 60.0%`), and `mod 16 == 15` false predictions actually rose (`72 -> 79`) because those spikes also entered via `z_mad >= 18`. We therefore kept the frozen model unchanged.

5. **Q: How did you detect and verify dataset shortcuts / source artifacts?**  
   **A:** We reconciled all **1,807** unique videos across 73 scenes, tested real vs. synthetic domain predictability, audited Stage 1 triggers modulo 16/32 (finding and masking the GOP=16 bias on cuts), and scanned all 73 sources for native frame duplicates—finding 24→30 fps telecine duplicates (`1 mod 5`) in `px_01.mp4` and `px_22.mp4` (`33/510` synthetic clips).

6. **Q: Why did your CNN fail initially, and does RF prove tree models are always better than deep learning?**  
   **A:** No—we explicitly do *not* claim CNNs are inherently worse. Our initial 1D-CNN failure (`0.45–0.50` AUC) was caused by unscaled features reaching $8.81 \times 10^7$ and 6-epoch training. After fixing scaling and early stopping, the 1D-CNN reached **0.8610** binary AUC (`0.9610` insertion). RF (`0.9026`) is retained because it handles mixed tabular ratios slightly better at small sample counts (`170–289` positives/class) and deploys on CPU without PyTorch.

7. **Q: How does the system behave on re-encoded videos from social media or editors?**  
   **A:** In our 150-video strict out-of-fold robustness test across random GOP (`8..250`), presets (`ultrafast`/`medium`), CRF `23–40`, 3 resolutions, and 30% double re-encoding, exact-type accuracy went from **57.3%** (86/150) to **58.7%** (88/150) and clean FA went from **13.3%** (4/30) to **10.0%** (3/30), showing stability rather than collapse.

8. **Q: What happened on the external VIFFD benchmark?**  
   **A:** First, our audit found VIFFD (`90` train, `10` test) has no README/CSV labels, only 4 filename-labeled `duplication` clips + 2 `clean` clips + 4 unlabeled Canon clips in Testing Data, and `anwar walk 2.avi`/`baby 3.avi` leak identically across VIFFD's own train/test split (though our model never trained on VIFFD). On our single frozen evaluation, it got **2/2** `clean` right (`0` FA) and **0/4** `duplication` right because VIFFD's `25 fps` static tripod clips undergo `25 -> 30 fps` frame duplication during resampling and have small paste jumps (`1.81–2.75` MAD) below Stage 1 triggers.

9. **Q: Can this run in real-world deployment without a GPU?**  
   **A:** Yes. The production Docker container is CPU-only (`requirements-prod.txt`, no PyTorch), loads `28.19 MB` of frozen scikit-learn/joblib models, downscales and streams uploads at `640x360`, enforces a `60 s` demo cap, and uses **205.14 MB peak RSS** (`< 400 MB`) on a full 60 s 1080p clip.

10. **Q: What are the top three improvements you would prioritize in future work?**  
    **A:** (1) Native-FPS feature extraction without `25 -> 30 fps` resampling (plus de-telecining filters) so frame-rate differences do not inject periodic duplicates; (2) Collecting a larger, balanced handheld moving-camera clean corpus (beyond $n=15$) to stabilize operating thresholds in wild footage; (3) Adding learned temporal optical-flow / frame-interpolation inconsistency features specifically targeting same-scene deletions and single-frame drops.
