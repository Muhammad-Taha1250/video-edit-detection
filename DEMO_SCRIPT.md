# VideoGuard Live Demo Script (`v5_twostage` + `v6` Decision Rules, `balanced` mode)

**Pre-flight:** Run `./scripts/start_all.sh`, confirm `http://127.0.0.1:5001/health` and `http://127.0.0.1:4000/api/health` return `"status":"ok"`, and open `http://localhost:5173`. Default mode is `balanced` (`DECISION_VERSION=v6`, frozen `v5_twostage` RF weights & thresholds unchanged).

---

## Clip 1 — Correct #1: Segment Insertion (`insertion_clip_16.mov`)
- **Path:** `~/fyp_data/v4_real_edits/videos/insertion_clip_16.mov` (~17 s runtime)
- **Live Output (`v6`):** `insertion` | **93.3%** | Reliability: **high** | Span: **Frames 209–259 (`6.97–8.63 s`)** *(true: `7.00–8.67 s`, frames 210–260)* | Rule: `R2_return_match(d=0)`
- **What to say:**
  - Show the timeline span and before/after junction frames, then download the **PDF report** to show the forensic header, edit type, confidence %, reliability, threshold mode, and candidate list.
  - **Honest disclosure:** *"This clip is one of our partner development clips (Clip A) that informed the R2 return-match rule (checking whether the frame before entry matches the frame after exit). We never used partner clips to pick the threshold—the `d <= 6` bit threshold was selected strictly via 5-fold out-of-fold CV (all 5 folds picked `6`). On our 1,617-video OOF benchmark, `v6` reaches **92.5% recall / 77.3% precision** on insertions (note: 54 non-insertion videos—mostly deletions/duplications—are still miscalled `insertion`)."*

---

## Clip 2 — Correct #2: Hard Scene Cut (`05_scene_cut_external.mp4`)
- **Path:** `~/fyp_data/demo_videos/05_scene_cut_external.mp4` (~4 s runtime)
- **Live Output (`v6`):** `scene_cut` | **94.0%** | Reliability: **high** | Frame: **74 (`2.47 s`)**
- **What to say:**
  - Point out the sharp single-junction localization and side-by-side Before/After visual comparison slider.
  - **Honest disclosure:** *"This clip is from a source seen during all-fold training and is shown purely to demonstrate the UI/scene-cut path, not as an unseen test claim. Our real generalization estimate is 5-fold source-grouped OOF: **92.7% recall / 100.0% precision** (`139/150`) for `scene_cut`."*

---

## Clip 3 — Correct #3: Frame Duplication (`duplication_clip_08.mov`)
- **Path:** `~/fyp_data/v4_real_edits/videos/duplication_clip_08.mov` (~13 s runtime)
- **Live Output (`v6`):** `duplication` | **12.7%** | Reliability: **low** | Span: **Frames 166–210 (`5.53–7.00 s`)** *(true paste: `5.57–7.07 s`, frames 167–212)* | Rule: `R3_lagged_run`
- **What to say:**
  - Highlight that the detector localizes the entire repeated paste span to within 1 frame using lagged perceptual-hash self-similarity (`R3`), while **honestly marking reliability as `low`** because the frozen Stage 2 RF probability at that junction is `< 50%`.
  - **Honest disclosure:** *"This is partner development Clip C, which exposed how ±2 lag jitter broke the original ±1 counter and motivated R3. On 5-fold OOF (`N=1,617`), `v6` reaches **68.3% recall / 96.9% precision** on duplication, and R3 fired on 7/7 true duplications with zero false alarms. On 25 fps low-motion VIFFD clips, however, 25→30 fps resampling still caused 0/4 misses."*

---

## Clip 4 — Clean Video (`src_08.MP4`)
- **Path:** `~/fyp_data/test_source_material/src_08.MP4` (~3.6 s runtime)
- **Live Output (`v6`):** `authentic` | Confidence: **n/a** (`null`) | Reliability: **n/a** | Message: **"No edit found at the current sensitivity"**
- **What to say:**
  - Download the **clean PDF report** to show that we deliberately removed misleading `"100% authentic / High confidence"` wording: both Web UI and PDF state *"No edits detected at the current sensitivity. This check cannot rule out subtle edits."*
  - **Honest limits:** *"On 5-fold OOF (`740` clean videos), overall clean false-alarm rate is **5.68%** (`42/740`): **2.77%** at CRF 28 and **3.51%** at CRF 34, rising to **11.07%** under heavy CRF 40 compression. Moving-camera clean validation is tiny ($n=15$, `20%` FA), so wild handheld FA is not guaranteed low. Out-of-scope edits like segment dimming (`3/3` flagged as `insertion`) or segment reversal (`7/7` flagged, mostly `duplication`/`insertion`, though whole-clip reversal stays `3/5` authentic) can also trigger temporal alarms."*

---

## Clip 5 — Uncertain Detection (`08_possible_edit_low_conf_clean.mp4`)
- **Path:** `~/fyp_data/demo_videos/08_possible_edit_low_conf_clean.mp4` (~4 s runtime)
- **Live Output (`v6`):** `possible_edit` *(raw: `frame_drop`)* | **40.7%** | Reliability: **low** | Frame: **63 (`2.10 s`)**
- **What to say:**
  - *"This clip is actually clean, and the model flagged frame 63 as a low-confidence `frame_drop` (`40.7%`). Because `frame_drop` has only **36.0% OOF precision** (mostly H.264 GOP=16 keyframe spikes), any `frame_drop` below 50% is automatically downgraded to **`possible_edit` (type uncertain, `low` reliability)**—prompting manual human inspection rather than overclaiming an exact edit type."*

---

## Clip 6 — Honest Miss (`clip1_deletion.mp4`)
- **Path:** `~/fyp_data/real_edits_test/clip1_deletion.mp4` (~2.6 s runtime)
- **Live Output (`v6`):** `authentic` | Confidence: **n/a** (`null`) | Reliability: **n/a** | Message: **"No edit found at the current sensitivity"** *(true: short same-shot deletion at `0.80 s`, `0.40 s` removed)*
- **What to say:**
  - *"We deliberately end with a real miss to show our boundary conditions. Short same-shot deletions look nearly identical to natural handheld motion and fall below Stage 1/Stage 2 triggers: on 5-fold OOF, `deletion` gets **51.8% any-edit flag** but only **19.6% exact-type recall** at balanced (**17.9% / 8.3%** at strict), and `frame_drop` gets **21.1% / 17.8%** at balanced (**10.6% / 8.3%** at strict). That is why a clean result only means no edit was detected at the current sensitivity—never cryptographic proof of authenticity."*
