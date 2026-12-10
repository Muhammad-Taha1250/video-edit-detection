# TASK A REPORT: VIFFD Dataset Audit, Duplicate Verification & Leakage Analysis

**Dataset Location:** `/Users/tahasmacbook/fyp_data/external/viffd`  
**Output Directory:** `ai-service/training_viffd/`  
**Execution Mode:** Read-only on dataset root; all outputs written exclusively inside `ai-service/training_viffd/`.

---

## 1. Executive Summary & Verification of Facts

| Claim / Fact | Verification Status | Empirical Finding |
| :--- | :--- | :--- |
| **Two flat folders** | **VERIFIED** | Exactly two directories: `Training Data` and `Testing Data`. Zero subdirectories in either folder. |
| **File counts** | **VERIFIED** | `Training Data`: exactly **90** visible video files (plus 1 hidden `.DS_Store`).<br>`Testing Data`: exactly **10** visible video files (0 hidden). Total = 100 video files. |
| **No README / label file** | **VERIFIED** | No README, `.csv`, `.txt`, `.json`, or label files exist in root or either split. |
| **Extensions: avi / AVI / mp4 only** | **VERIFIED** | Training: 51 `.mp4`, 34 `.avi`, 5 `.AVI`.<br>Testing: 8 `.avi`, 2 `.mp4`. No other file formats exist. |
| **Labels in filenames** | **VERIFIED** | Exactly **4** files (all in `Testing Data`) contain label strings of the form `copy A-B to C...`. |
| **Split overlap (`anwar walk 2.avi`, `baby 3.avi`)** | **VERIFIED** | Both files exist in both train and test splits with different MD5 hashes. **Every single video frame is 100% pixel-identical**. The MD5 differences are strictly container padding and XMP metadata timestamps. **Confirms critical train/test leakage.** |

---

## 2. Test File Duplication Label Analysis & Peak Verification

Four test videos encode copy-move / duplication manipulations directly in their filenames. Per the addendum specification, the labels were parsed into candidate start/end frames marked *"from filename, unverified"* and then verified by analyzing the inter-frame difference peak at the paste point and computing pairwise frame difference metrics.

### Verification Results Table

| Filename | Filename Label (Unverified) | Decoded Frames | Verified Paste Point ($C$) | Peak Metric & Rank | Verified Ground Truth Copied $\to$ Pasted | Verification Evidence |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `copy 1 - 175 to 175 end salman run3_1.avi` | `copy 1 - 175 to 175 end` | 298 | **Frame 176** (transition $175 \to 176$) | Peak diff: **2.338** (Rank 1 out of 297, **3.93 $\sigma$** above mean 0.648) | **Frames 1–123 $\to$ Frames 176–298** | Frame 1 $\equiv$ Frame 176 (diff = 0.0000); Frame 2 $\approx$ Frame 177 (diff = 0.0740); Frame 3 $\equiv$ Frame 178 (diff = 0.0000). Total frames = $175 + 123 = 298$. |
| `copy 1-100 to 101 end haiyong walk2.avi` | `copy 1-100 to 101 end` | 150 | **Frame 101** (transition $100 \to 101$) | Boundary jump: diff spikes from 0.275 ($99 \to 100$) to **2.136** ($100 \to 101$) | **Frames 1–50 $\to$ Frames 101–150** | **Exact pixel match (diff = 0.0000) across all 50 pasted frames**: Frame $k \equiv$ Frame $100+k$ for all $k \in [1, 50]$. Total frames = $100 + 50 = 150$. |
| `copy 1-100-to 101 end nemo ball4_1.mp4` | `copy 1-100 to 101 end` | 195 | **Frame 101** (transition $100 \to 101$) | Peak diff: **2.750** (Rank 1 out of 194, **2.57 $\sigma$** above mean 0.987) | **Frames 1–95 $\to$ Frames 101–195** | Mean diff between frames $1..95$ and $101..195$ is **0.3115** (difference due only to lossy H.264 macroblock compression). |
| `copy 100-125 to 126-151 nemo ball4_1.mp4` | `copy 100-125 to 126-151` | 195 | **Frame 126** (transition $125 \to 126$) | Boundary spike: diff jumps from 0.572 ($124 \to 125$) to **1.807** ($125 \to 126$), then drops to 0.510 ($126 \to 127$) | **Frames 100–125 $\to$ Frames 126–151** | Replacement copy-move: Frames 100–125 copied to overwrite 126–151. Best match for Frame 100 across the entire video is Frame 126 (diff = 0.7325; segment mean diff = 0.6704). |

### Remaining 6 Test Files
For the remaining 6 test files (`cannon ixus 230 hs outdoor day tripod light boy walk1 (10) (1).avi`, `cannon ixus 230 hs outdoor day tripod light boy walk1 (16).avi`, `canon ixus 230 hs indoor day tripod light ball1 (2).avi`, `canon ixus 230 hs indoor day tripod out light (4).avi`, `anwar walk 2.avi`, and `baby 3.avi`):
- None possess label strings or documentation.
- For `anwar walk 2.avi` and `baby 3.avi`, content is verified as authentic/unaltered camera video (identical to training set).
- For the 4 Canon camera clips, no label can be derived. Following the rule *"If a label or a source cannot be derived, write 'unknown'. Do not guess."*, their label is assigned **`unknown`**.

---

## 3. Train vs. Test Split Overlap & Leakage Analysis

Two filenames exist in both `Training Data` and `Testing Data`:
1. `anwar walk 2.avi`
2. `baby 3.avi`

Despite differing MD5 hashes, in-depth frame-by-frame decoding and bitstream inspection reveal that **neither video has diverged or been edited in content**.

### A. `anwar walk 2.avi`

| Parameter | Training Data | Testing Data | Match / Verdict |
| :--- | :--- | :--- | :--- |
| **File Size** | 569,158 bytes | 564,588 bytes | Difference of 4,570 bytes |
| **MD5 Hash** | `75b7e855a63ee5cb7fde526d6eda7f60` | `7d01a831b7764e7f0a9e127171aa683c` | Differing MD5 |
| **Frame Count** | **195 frames** | **195 frames** | **Exact match (195 vs 195)** |
| **Resolution & FPS** | 720x404 @ 25.00 fps | 720x404 @ 25.00 fps | Exact match |
| **First Divergent Frame** | **None (0 divergence)** | **None (0 divergence)** | **All 195 frames identical** |
| **Pixel Difference** | Mean diff = **0.0000** | Max diff = **0.0000** | **100% pixel-identical (195/195)** |
| **Cause of Difference** | RIFF chunk header at byte offset 4; container metadata chunk `Cr8r` (Creator tag) at byte 9,014 in Train vs standard `JUNK` padding chunk in Test. | | Container / metadata only |
| **Leakage Verdict** | **CRITICAL SOURCE LEAK / DUPLICATE LEAKAGE** | | **Identical video in both splits** |

### B. `baby 3.avi`

| Parameter | Training Data | Testing Data | Match / Verdict |
| :--- | :--- | :--- | :--- |
| **File Size** | 371,552 bytes | 371,552 bytes | **Exact byte length match (371,552)** |
| **MD5 Hash** | `d223bbf490ed1b1014f5d3acd1f75d00` | `222b36c344bfff51e9162557fb214430` | Differing MD5 |
| **Frame Count** | **126 frames** | **126 frames** | **Exact match (126 vs 126)** |
| **Resolution & FPS** | 720x404 @ 25.00 fps | 720x404 @ 25.00 fps | Exact match |
| **First Divergent Frame** | **None (0 divergence)** | **None (0 divergence)** | **All 126 frames identical** |
| **Pixel Difference** | Mean diff = **0.0000** | Max diff = **0.0000** | **100% pixel-identical (126/126)** |
| **Cause of Difference** | Exactly 181 differing bytes between offsets 367,870 and 369,186 inside the embedded Adobe After Effects CS6 XMP metadata block: `<xmp:MetadataDate>2018-08-25T07:33:18-07:00` (Train) vs `2019-03-10T15:38:47+08:00` (Test). | | Embedded XMP timestamp only |
| **Leakage Verdict** | **CRITICAL SOURCE LEAK / DUPLICATE LEAKAGE** | | **Identical video in both splits** |

### Leakage Summary
- **Is this a source leak?** **YES**. Both `anwar walk 2.avi` and `baby 3.avi` are 100% pixel-identical across all frames between training and testing splits.
- In addition, Training Data contains `anwar walk 2 (1).avi` (exact bitwise duplicate of train `anwar walk 2.avi`) and `anwar walk 2.mp4` (re-encoded version of the same video), as well as `baby 3.mp4` (re-encoded version of `baby 3.avi`).
- Any model evaluated on `Testing Data` will suffer from severe data contamination if trained on `Training Data` without removing or isolating these sources.

---

## 4. Source ID Rule Application & Multi-File Group Verification

### Rule Definition
`source_id = lowercase(basename).removesuffix('.ext').removesuffix(' (1)').strip()`

### Multi-File Duplicate Verification Methodology
For every candidate duplicate group identified by the source ID rule, all video pairs were tested using:
1. Frame count match ($N_1 == N_2$).
2. Frame rate match ($\text{FPS}_1 \approx \text{FPS}_2$).
3. Resolution match ($W_1 \times H_1 == W_2 \times H_2$).
4. Mean absolute pixel difference on the first 100 frames at $160 \times 90$ grayscale:
   $$\bar{D}_{100} = \frac{1}{\min(100, N_1, N_2)} \sum_{k=1}^{K} \frac{1}{160 \cdot 90} \sum_{x,y} |F_1^{(k)}(x,y) - F_2^{(k)}(x,y)|$$

### Findings

#### A. Files Differing Only by `" (1)"` Suffix
There are 5 pairs in `Training Data` differing only by `" (1)"`:
1. `anwar walk 2 (1).avi` vs `anwar walk 2.avi`: **Exact Bitwise MD5 Duplicate** (`75b7e855a63ee5cb7fde526d6eda7f60`), $\bar{D}_{100} = 0.0000$.
2. `baby 1 (1).avi` vs `baby 1.avi`: **Exact Bitwise MD5 Duplicate** (`96a6d989069f266ff38f4cfde06e91c9`), $\bar{D}_{100} = 0.0000$.
3. `baby run2 (1).avi` vs `baby run2.avi`: **Exact Bitwise MD5 Duplicate** (`edd6cf290b7f3530645a076e7a1bf9e5`), $\bar{D}_{100} = 0.0000$.
4. `children run1 (1).mp4` vs `children run1.mp4`: **Exact Bitwise MD5 Duplicate** (`d7aebb23c0d3020455b4331a188d9634`), $\bar{D}_{100} = 0.0000$.
5. `haiyong1 (1).mp4` vs `haiyong1.mp4`: **Exact Bitwise MD5 Duplicate** (`2241b41193b2b73f16cd2f041706d455`), $\bar{D}_{100} = 0.0000$.

*Note on Testing Data:* `cannon ixus 230 hs outdoor day tripod light boy walk1 (10) (1).avi` ends with `" (1)"`, but there is no corresponding file without `" (1)"` in the dataset.

#### B. Files Differing Only by Extension (`.avi` vs `.mp4`)
There are **24 pairs** in `Training Data` that share the exact same source base name across `.avi` and `.mp4`:
- All 24 pairs share identical resolution (**720x404**) and identical frame rate (**25.00 fps**).
- The `.mp4` versions are re-encoded copies (H.264 / AVC in MPEG-4 container) of the raw AVI files.
- Decoded frame counts differ by at most 1 to 3 frames at the container end (standard container GOP/muxing padding).
- Mean frame difference on first 100 frames at $160 \times 90$ grayscale is very low (typically $0.36$ to $3.98$), confirming identical underlying video content subject to lossy compression.

Full pairwise metrics for all 42 comparisons are recorded in `ai-service/training_viffd/duplicate_pairs.csv`.

---

## 5. Artifacts Created in `ai-service/training_viffd/`

All generated files reside strictly inside `ai-service/training_viffd/`:

1. `viffd_manifest.csv`:
   - Comprehensive 100-video manifest (90 train, 10 test) with columns: `split`, `filename`, `filesize_bytes`, `md5`, `width`, `height`, `fps`, `actual_frames`, `reported_frames`, `codec_fourcc`, `derived_source_id`, `canonical_source`, `tamper_type`, `label_raw`, `src_start_frame`, `src_end_frame`, `paste_start_frame`, `paste_end_frame`, `verification_status`, `leakage_status`, `notes`.
2. `viffd_leakage.csv`:
   - Structured audit of train/test overlap (`anwar walk 2.avi` and `baby 3.avi`), reporting byte differences, frame counts, divergence points, and leakage verdicts.
3. `viffd_test_duplications.csv`:
   - Ground-truth verification table for the 4 copy test videos, detailing unverified filename labels, verified paste points, transition peak magnitudes/ranks, and frame match proof.
4. `duplicate_pairs.csv` & `duplicate_pairs.json`:
   - Pairwise verification metrics across all 42 candidate duplicate pairs (frame count match, fps match, resolution match, 100-frame mean grayscale difference, and verdict).
5. `TASK_A_REPORT.md`:
   - This verification report.
