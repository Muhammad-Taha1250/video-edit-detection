import time
import json
from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import structural_similarity as _ssim

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

# 3 videos of different resolutions
test_videos = [
    # 1. 1080p (1920x1080)
    DATA_ROOT / "Frame-Deletion/008_Del_021_028_CCTV Moving Person(N).mp4",
    # 2. 720p (1280x720)
    DATA_ROOT / "Frame-Deletion/008_Del_020_027_CCTV Bikes in Fog.mp4",
    # 3. 640x480 VGA
    DATA_ROOT / "Frame-Duplication/010_Dup_065_074_CCTV Customer Shoes(M).mp4"
]

def extract_27_features_grayscale_160x90(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    frames_gray = []
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        # Grayscale 160x90 per prompt instruction
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA)
        frames_gray.append(small)
    cap.release()
    
    n_frames = len(frames_gray)
    if n_frames < 2:
        return np.zeros((0, 27)), n_frames
        
    n_pairs = n_frames - 1
    raw_feats = np.zeros((n_pairs, 7), dtype=np.float32)
    
    # Pre-instantiate ORB detector
    orb = cv2.ORB_create(nfeatures=100)
    
    # 1. Raw 7 features per pair
    for i in range(n_pairs):
        a = frames_gray[i]
        b = frames_gray[i+1]
        
        # 0: Normalized histogram diff (grayscale 32 bins)
        ha = cv2.calcHist([a], [0], None, [32], [0, 256]).flatten()
        hb = cv2.calcHist([b], [0], None, [32], [0, 256]).flatten()
        ha = ha / (ha.sum() + 1e-6)
        hb = hb / (hb.sum() + 1e-6)
        raw_feats[i, 0] = np.sum(np.abs(ha - hb))
        
        # 1: SSIM distance
        val_ssim = _ssim(a, b, win_size=7, data_range=255)
        raw_feats[i, 1] = 1.0 - val_ssim
        
        # 2: Pixel MAD
        raw_feats[i, 2] = np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))
        
        # 3: Canny edge diff
        ea = cv2.Canny(a, 50, 150).astype(np.float32)
        eb = cv2.Canny(b, 50, 150).astype(np.float32)
        raw_feats[i, 3] = np.mean(np.abs(ea - eb))
        
        # 4: pHash distance (DCT 32x32 -> top 8x8)
        img_a = cv2.resize(a, (32, 32)).astype(np.float32)
        img_b = cv2.resize(b, (32, 32)).astype(np.float32)
        dct_a = cv2.dct(img_a)[:8, :8].flatten()
        dct_b = cv2.dct(img_b)[:8, :8].flatten()
        bits_a = dct_a[1:] > ((dct_a.sum() - dct_a[0]) / 63.0)
        bits_b = dct_b[1:] > ((dct_b.sum() - dct_b[0]) / 63.0)
        raw_feats[i, 4] = np.sum(bits_a != bits_b)
        
        # 5: Farneback optical flow magnitude
        flow = cv2.calcOpticalFlowFarneback(
            a, b, None, pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.1, flags=0
        )
        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        raw_feats[i, 5] = float(np.mean(mag))
        
        # 6: ORB feature match ratio
        kp_a, des_a = orb.detectAndCompute(a, None)
        kp_b, des_b = orb.detectAndCompute(b, None)
        if des_a is not None and des_b is not None and len(des_a) > 0 and len(des_b) > 0:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des_a, des_b)
            raw_feats[i, 6] = len(matches) / max(len(kp_a), len(kp_b), 1)
        else:
            raw_feats[i, 6] = 0.0

    # 2. Context features (7) - rolling median ratio k=5
    ctx_feats = np.zeros((n_pairs, 7), dtype=np.float32)
    k = 5
    for j in range(7):
        col = raw_feats[:, j]
        for i in range(n_pairs):
            win = col[max(0, i - k): min(n_pairs, i + k + 1)]
            med = np.median(win) + 1e-6
            ctx_feats[i, j] = col[i] / med
            
    # 3. Robust normalized features (7) - median & MAD
    rob_feats = np.zeros((n_pairs, 7), dtype=np.float32)
    for j in range(7):
        col = raw_feats[:, j]
        med = np.median(col)
        mad = np.median(np.abs(col - med)) + 1e-6
        rob_feats[:, j] = (col - med) / mad
        
    # 4. Long-context step features (3) - flow, mad, phash
    step_feats = np.zeros((n_pairs, 3), dtype=np.float32)
    step_indices = [5, 2, 4] # flow, mad, phash
    w_step = 15
    for s_idx, f_col in enumerate(step_indices):
        col = raw_feats[:, f_col]
        for i in range(n_pairs):
            prev_win = col[max(0, i - w_step): i]
            next_win = col[i + 1: min(n_pairs, i + 1 + w_step)]
            m_prev = np.mean(prev_win) if len(prev_win) > 0 else col[i]
            m_next = np.mean(next_win) if len(next_win) > 0 else col[i]
            std_local = np.std(col[max(0, i - w_step): min(n_pairs, i + 1 + w_step)]) + 1e-6
            step_feats[i, s_idx] = (m_next - m_prev) / std_local
            
    # 5. Self-similarity features (3)
    self_feats = np.zeros((n_pairs, 3), dtype=np.float32)
    # min_dist, best_lag, lag_run
    # using phash distances
    for i in range(n_pairs):
        # search window [t-200, t-10]
        lag_start = max(0, i - 200)
        lag_end = max(0, i - 10)
        if lag_end > lag_start:
            cand_phash = raw_feats[lag_start:lag_end, 4]
            cur_p = raw_feats[i, 4]
            diffs = np.abs(cand_phash - cur_p)
            self_feats[i, 0] = np.min(diffs)
            self_feats[i, 1] = float(i - (lag_start + np.argmin(diffs)))
            self_feats[i, 2] = float(np.sum(diffs < 3.0))
        else:
            self_feats[i, 0] = 64.0
            self_feats[i, 1] = 0.0
            self_feats[i, 2] = 0.0

    all_27 = np.hstack([raw_feats, ctx_feats, rob_feats, step_feats, self_feats])
    return all_27, n_frames

print("==================== MEASURING 27-FEATURE EXTRACTION SPEED ====================")
print("Single-process baseline (grayscale 160x90)\n")

benchmark_results = []
tot_frames = 0
tot_time = 0.0

for vp in test_videos:
    cap = cv2.VideoCapture(str(vp))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    t0 = time.perf_counter()
    feats, n_f = extract_27_features_grayscale_160x90(vp)
    t1 = time.perf_counter()
    
    elapsed = t1 - t0
    fps = n_f / elapsed if elapsed > 0 else 0.0
    
    res_str = f"{orig_w}x{orig_h}"
    benchmark_results.append({
        "video": vp.name,
        "resolution": res_str,
        "frames": n_f,
        "time_sec": round(elapsed, 4),
        "fps": round(fps, 2)
    })
    tot_frames += n_f
    tot_time += elapsed
    print(f"MEASURED: {vp.name:<40} ({res_str}, {n_f:3d} frames): {elapsed:.3f}s -> {fps:5.1f} FPS")

avg_single_fps = tot_frames / tot_time
print(f"\nOVERALL MEASURED BENCHMARK: {tot_frames} frames in {tot_time:.3f}s -> {avg_single_fps:.2f} frames/sec (single process)")

# Total dataset numbers
TOTAL_CSVTED_FRAMES = 209225 # Measured total across 611 videos
TOTAL_CSVTED_VIDEOS = 611

# 5 workers estimate on 6-core machine (at most 5 workers per prompt)
# Real-world multi-process efficiency on 5 workers: ~80% scaling due to Python multiprocessing/IPC
est_5worker_fps_linear = avg_single_fps * 5.0
est_5worker_fps_realistic = avg_single_fps * 5.0 * 0.85 # 85% parallel efficiency

est_total_sec_single = TOTAL_CSVTED_FRAMES / avg_single_fps
est_total_sec_5w_linear = TOTAL_CSVTED_FRAMES / est_5worker_fps_linear
est_total_sec_5w_realistic = TOTAL_CSVTED_FRAMES / est_5worker_fps_realistic

print("\n==================== ESTIMATION FOR ALL 611 VIDEOS (5 WORKERS) ====================")
print(f"Total dataset frames to process: {TOTAL_CSVTED_FRAMES} frames across {TOTAL_CSVTED_VIDEOS} videos")
print(f"ESTIMATE (Single Process, 1 worker @ {avg_single_fps:.2f} FPS):")
print(f"  {est_total_sec_single:.1f} seconds = {est_total_sec_single/60:.1f} minutes = {est_total_sec_single/3600:.2f} hours")
print(f"ESTIMATE (5 Workers, Ideal Linear Scaling @ {est_5worker_fps_linear:.2f} FPS):")
print(f"  {est_total_sec_5w_linear:.1f} seconds = {est_total_sec_5w_linear/60:.1f} minutes = {est_total_sec_5w_linear/3600:.2f} hours")
print(f"ESTIMATE (5 Workers, Realistic 85% Efficiency @ {est_5worker_fps_realistic:.2f} FPS):")
print(f"  {est_total_sec_5w_realistic:.1f} seconds = {est_total_sec_5w_realistic/60:.1f} minutes = {est_total_sec_5w_realistic/3600:.2f} hours")

summary = {
    "measurements": {
        "benchmark_videos": benchmark_results,
        "total_benchmark_frames": tot_frames,
        "total_benchmark_time_seconds": round(tot_time, 4),
        "measured_single_worker_fps": round(avg_single_fps, 2)
    },
    "estimates": {
        "target_videos": TOTAL_CSVTED_VIDEOS,
        "target_frames": TOTAL_CSVTED_FRAMES,
        "max_workers": 5,
        "estimated_single_worker_hours": round(est_total_sec_single / 3600, 2),
        "estimated_5_workers_ideal_minutes": round(est_total_sec_5w_linear / 60, 1),
        "estimated_5_workers_realistic_minutes": round(est_total_sec_5w_realistic / 60, 1),
        "estimated_5_workers_realistic_hours": round(est_total_sec_5w_realistic / 3600, 2)
    }
}

with open(OUT_DIR / "feature_extraction_benchmark_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nSaved benchmark and estimation summary to {OUT_DIR / 'feature_extraction_benchmark_summary.json'}")
