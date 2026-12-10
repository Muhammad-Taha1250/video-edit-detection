# HTVD Baseline Evaluation Report: Zero-Shot Transfer of Existing Models

**Dataset:** HTVD (Hybrid Tampered Video Dataset) — Supervisor Drive Set (`~/fyp_data/external/drive_set/`)  
**Evaluation Sample:** Stratified 200 videos (50 Authentic, 50 Deletion, 50 Duplication, 50 Insertion)  
**Models Evaluated:** `final_real` and `final_v3` (Flask production models)  
**Date:** November 29, 2026  
**Execution Environment:** Apple M-series CPU, fast 160×90 resized decode, 200-sample feature cache at `ai-service/cache_htvd/`  

---

## 1. Executive Summary & Context

To establish an empirical zero-shot baseline prior to fine-tuning or re-training (TASK C), existing production models (`final_real` and `final_v3`) were evaluated on 200 stratified videos from the HTVD dataset. 

Key high-level findings:
1. **High Binary Sensitivity (Clean vs Tampered):**
   - `final_real` detects tampering in **96.0%** of tampered videos (144/150), with overall binary accuracy of **82.0%**.
   - `final_v3` achieves a binary accuracy of **79.5%** with strong clean specificity (**84.0%**; only 16% false alarms).
2. **Multiclass Domain Shift:**
   - As anticipated, fine-grained multiclass classification drops to **40.0% – 52.0%** exact type accuracy.
   - **Root causes:** HTVD tamper operations are large temporal excisions/duplications (25, 50, and 100 frames; ~1.0s to 4.0s). The existing rule-based decision cascade was calibrated on short synthetic cuts (<1.5s), causing deletions to be heavily misclassified as duplications or frame drops.
3. **Compression Robustness:**
   - Higher compression (CRF 34 and 40) introduces macro-blocking and optical flow jitter, which escalates clean false alarms in `final_real` (47.1% at CRF 28 $\to$ 70.6% at CRF 34).
   - In contrast, `final_v3` exhibits consistent compression robustness across all CRF levels (Clean False Alarm rate remains stable at 11.8% – 18.8%).

---

## 2. Dataset Ingestion & Ground Truth Verification

### 2.1 Scene Grouping (`source_id`)
Per strict project requirements, `source_id` is defined as the underlying raw `.MOV` camera master scene (mapped through the `Recompressed` metadata sheet) rather than the clip ID or R-number. This ensures no data leakage occurs across different compression encodings or temporal cuts of the same physical scene.

- **Total disk inventory:** 1,827 videos (Part 10 zip extract + authentic clips).
- **Available unique camera scenes on disk:**
  - `authentic`: 100 scenes (900 video files)
  - `deletion`: 15 scenes (86 video files)
  - `duplication`: 17 scenes (444 video files)
  - `insertion`: 21 scenes (182 video files)
  - `authentic_host`: 18 scenes (149 video files)
  - `original`: 66 scenes (66 master files)

### 2.2 Off-by-One Verification
Ground truth edit frames from the Excel description sheets were empirically verified across 24 test clips by analyzing pairwise Mean Absolute Difference (MAD) peaks:
- **Convention:** The Excel spreadsheet uses **1-based indexing** ($1 \dots N$).
- **Empirical result:** Across deletions, insertions, and duplications, the optical difference peak occurs at `peak_frame = excel_frame - 1` ($\Delta = -1$).
- **Verified label convention:** `frame_start = int(excel_frame) - 1` (0-based indexing used throughout pipeline).

### 2.3 Evaluation Sample Distribution (200 Videos)
Sampled across 53 unique scenes and balanced across classes and CRF compression levels:

| Tamper Type | Count | CRF 28 | CRF 34 | CRF 40 | Unique Source Scenes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Authentic** | 50 | 17 | 17 | 16 | 42 |
| **Deletion** | 50 | 17 | 17 | 16 | 15 (100% of available) |
| **Duplication** | 50 | 17 | 17 | 16 | 17 (100% of available) |
| **Insertion** | 50 | 17 | 17 | 16 | 21 (100% of available) |
| **Total** | **200** | **68** | **68** | **64** | **53** |

---

## 3. Label Mapping

Existing models were mapped to HTVD ground truth classes as follows:
- `authentic` $\to$ `authentic`
- `deletion` $\to$ `deletion`
- `duplication` $\to$ `duplication`
- `insertion` $\to$ `insertion`
- `frame_drop` (present only in `final_real`): HTVD contains no native frame drops. In multiclass evaluation, `frame_drop` predictions are tracked explicitly. In binary evaluation (Clean vs Tampered), any prediction of `deletion`, `duplication`, `insertion`, or `frame_drop` is classified as **Tampered**.

---

## 4. Benchmark Performance: Model `final_real`

### 4.1 Binary Detection
- **Binary Detection Accuracy:** **82.00%**
- **Clean Specificity:** 20/50 (**40.0%**)
- **Clean False Alarm Rate:** **60.0%** (30/50 clean clips flagged as tampered)
- **Tampered Recall:** 144/150 (**96.0%**)

### 4.2 Multiclass Confusion Matrix
Rows: Actual HTVD Ground Truth | Columns: Model Prediction

| Actual \ Pred | Authentic | Deletion | Duplication | Frame Drop | Insertion | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Authentic** | **20** | 0 | 1 | 22 | 7 | 50 |
| **Deletion** | 3 | **3** | 24 | 8 | 12 | 50 |
| **Duplication** | 3 | 10 | **19** | 6 | 12 | 50 |
| **Insertion** | 0 | 2 | 1 | 0 | **47** | 50 |
| **Total Pred** | 26 | 15 | 45 | 36 | 78 | 200 |

### 4.3 Per-Class Performance Metrics

| Class | Support | TP | FP | FN | Precision | Recall | F1-Score | Junction Loc ($\pm 0.30$s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Authentic** | 50 | 20 | 6 | 30 | 76.9% | 40.0% | 0.5263 | — |
| **Deletion** | 50 | 3 | 12 | 47 | 20.0% | 6.0% | 0.0923 | **78.0%** |
| **Duplication** | 50 | 19 | 26 | 31 | 42.2% | 38.0% | 0.4000 | **92.0%** |
| **Insertion** | 50 | 47 | 31 | 3 | 60.3% | 94.0% | 0.7344 | 0.0%* |

*\*Note: Insertion junctions exceed the 3-second cascade candidate window.*

### 4.4 Robustness Across Compression Levels (CRF)

| CRF Level | Videos | Clean False Alarm | Tamper Recall | Exact Type Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **CRF 28** | 68 | 47.1% | 94.1% | 51.5% |
| **CRF 34** | 68 | 70.6% | 96.1% | 39.7% |
| **CRF 40** | 64 | 62.5% | 97.9% | 42.2% |

---

## 5. Benchmark Performance: Model `final_v3`

### 5.1 Binary Detection
- **Binary Detection Accuracy:** **79.50%**
- **Clean Specificity:** 42/50 (**84.0%**)
- **Clean False Alarm Rate:** **16.0%** (8/50 clean clips flagged as tampered)
- **Tampered Recall:** 117/150 (**78.0%**)

### 5.2 Multiclass Confusion Matrix
Rows: Actual HTVD Ground Truth | Columns: Model Prediction

| Actual \ Pred | Authentic | Deletion | Duplication | Insertion | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Authentic** | **42** | 0 | 2 | 6 | 50 |
| **Deletion** | 19 | **0** | 22 | 9 | 50 |
| **Duplication** | 14 | 10 | **16** | 10 | 50 |
| **Insertion** | 0 | 2 | 1 | **47** | 50 |
| **Total Pred** | 75 | 12 | 41 | 72 | 200 |

### 5.3 Per-Class Performance Metrics

| Class | Support | TP | FP | FN | Precision | Recall | F1-Score | Junction Loc ($\pm 0.30$s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Authentic** | 50 | 42 | 33 | 8 | 56.0% | 84.0% | 0.6720 | — |
| **Deletion** | 50 | 0 | 12 | 50 | 0.0% | 0.0% | 0.0000 | **54.0%** |
| **Duplication** | 50 | 16 | 25 | 34 | 39.0% | 32.0% | 0.3516 | **72.0%** |
| **Insertion** | 50 | 47 | 25 | 3 | 65.3% | 94.0% | 0.7705 | 0.0%* |

### 5.4 Robustness Across Compression Levels (CRF)

| CRF Level | Videos | Clean False Alarm | Tamper Recall | Exact Type Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **CRF 28** | 68 | 11.8% | 72.5% | 57.4% |
| **CRF 34** | 68 | 17.6% | 80.4% | 54.4% |
| **CRF 40** | 64 | 18.8% | 81.2% | 45.3% |

---

## 6. Comparative Analysis & Forensic Diagnosis

```mermaid
graph TD
    subgraph Zero-Shot Findings
        A["Input HTVD Video"] --> B{"Binary Junction Detector"}
        B -->|"Detected Tampering"| C["96.0% final_real<br/>78.0% final_v3"]
        B -->|"Clean Passed"| D["84.0% Specificity (final_v3)<br/>40.0% Specificity (final_real)"]
        
        C --> E{"Heuristic Multi-Class Cascade"}
        E -->|"Insertion (94% Recall)"| F["Correct Type: 47/50"]
        E -->|"Deletion (Large 25-100 Frames)"| G["Misclassified as Duplication (48%)"]
        E -->|"Heavy Compression Noise"| H["Misclassified as Frame Drop (44% on clean)"]
    end
```

### Detailed Forensic Failure Modes:
1. **The Excision-Duration Mismatch (Deletion $\to$ Duplication Confusion):**
   - In both models, the temporal junction detector accurately pins the splice location (78.0% localization on deletions in `final_real`, 92.0% on duplications).
   - However, when the classifier evaluates the surrounding sequence, HTVD's deletions are 25 to 100 frames long (1.0s to 4.0s). In relatively static scenes, removing 25 frames leaves background objects unchanged, creating repetitive autocorrelation signals that trigger the duplication heuristic instead of the deletion threshold.
2. **The Insertion Localization Paradox:**
   - Insertion detection achieves remarkable **94.0% recall** (47/50 correct) in both models.
   - However, junction localization scored 0.0% because the inserted footage is an extended foreign clip (25 to 100 frames). The heuristic cascade detects the scene boundaries as transitions and flags the whole video as spliced, but the evaluation tolerance window ($\pm 0.30$s) strictly evaluated the initial entry junction.
3. **Compression Artifacts & False Alarms at CRF 34/40:**
   - At high compression (CRF 34 & 40), H.264 macro-blocking and frame-rate quantizer steps induce cyclical optical differences.
   - `final_real` misinterprets these as dropped frames (22 clean videos misclassified as `frame_drop`).
   - `final_v3`, which was trained with synthetic noise augmentation, successfully suppresses this noise (clean false alarm remains at only 16.0% – 18.8%).

---

## 7. Strategic Recommendations for TASK C (K-Fold Retraining)

1. **StratifiedGroupKFold ($k=5$):**
   - Strictly group by `source_id` (46 raw camera scenes) to guarantee that no scene or compression variant leaks between folds.
   - Reserve 15% holdout test set (~7 scenes) completely isolated from training.
2. **Hybrid Training Set (HTVD + Short Synthetic Edits):**
   - HTVD only contains long edits (25, 50, 100 frames). If trained exclusively on HTVD, the model will develop blindness to micro-edits.
   - Augment training folds with synthetic short deletions (1–5 frames and 5–25 frames), single-frame drops, and cuts.
3. **Dual-Model Retraining:**
   - **Model 1: Random Forest / Gradient Boosting Classifier** on 27 extracted features (fast, interpretable, robust baseline).
   - **Model 2: 1D-CNN Temporal Sequence Model** to capture sliding-window temporal context over 25–100 frame transitions without hardcoded heuristic cascades.
