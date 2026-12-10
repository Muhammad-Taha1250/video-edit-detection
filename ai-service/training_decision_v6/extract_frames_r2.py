"""Extract pHash + HSV-hist of the frames needed by R2 (frame before entry / frame after exit) for every
eligible hard-cut pair. Reads videos only; writes a small pickle. Never touches final_test_clips."""
import sys, pickle, subprocess, time
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AI
from pipeline.features_v2 import _dct_phash_uint64, _resize_frame

OUT = Path(__file__).resolve().parent
HARD = 16.0  # hard-cut := pHash jump >= 16 at the candidate (fixed before evaluation)
d = pickle.load(open(OUT / "cache_r1.pkl", "rb"))
V = d["V"]
man = pd.read_csv(AI / "dataset" / "full_dataset_manifest.csv").drop_duplicates("video").set_index("video")


def pairs_of(cands, feats_phash):
    hc = [c for c in cands if feats_phash[c] >= HARD]
    return [(e, x) for i, e in enumerate(hc) for x in hc[i + 1:] if 5 <= x - e <= 150]


def hist(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]).astype(np.float32).ravel()
    return (h / max(h.sum(), 1)).astype(np.float16)


def decode_needed(path, needed, stride_target=30.0):
    cap = cv2.VideoCapture(str(path)); fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0); cap.release()
    stride = max(1, int(round(fps / stride_target)))
    vf = "scale=320:320:force_original_aspect_ratio=decrease" + (",fps=30" if stride == 1 else "")
    pr = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-frames:v", "1", "-f", "image2", "-vcodec", "png", "-"], capture_output=True)
    f0 = cv2.imdecode(np.frombuffer(pr.stdout, np.uint8), cv2.IMREAD_COLOR)
    h, w = f0.shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=h * w * 3 * 8)
    out, raw_i, kept = {}, 0, 0
    last = max(needed)
    while kept <= last + 1:
        b = p.stdout.read(h * w * 3)
        if len(b) < h * w * 3:
            break
        if stride > 1 and raw_i % stride:
            raw_i += 1; continue
        raw_i += 1
        if kept in needed:
            fr = _resize_frame(np.frombuffer(b, np.uint8).reshape(h, w, 3))
            out[kept] = (_dct_phash_uint64(fr), hist(fr))
        kept += 1
    p.kill(); p.wait()
    return out, kept


res, skipped, t0 = {}, [], time.time()
jobs = []
for v, dd in V.items():
    ph = None
    # feats phash column = Xo/Xn column 0 (phash_jump) per candidate; need per-row phash for all rows -> use cached feats
    jobs.append(v)
cv_feats = {}
from common import load_cached_videos
cvv = load_cached_videos()
for n, v in enumerate(jobs):
    feats = cvv[v][1]
    ph = feats[:, 4]
    prs = set(pairs_of(dd := V[v], ph) if False else []) | set(pairs_of(V[v]["old"], ph)) | set(pairs_of(V[v]["new"], ph))
    if not prs:
        continue
    needed = set()
    for e, x in prs:
        needed |= {e, e + 1, x, x + 1}
    path = man.loc[v, "path"]
    if "final_test" in str(path):
        skipped.append((v, "final_test excluded")); continue
    if not Path(path).exists():
        skipped.append((v, "missing")); continue
    got, kept = decode_needed(path, needed)
    chk = [(int(int(got[e][0] ^ got[e + 1][0]).bit_count()), float(feats[e, 4])) for e, x in prs if e in got and e + 1 in got]
    res[v] = dict(pairs=sorted(prs), frames=got, phash_check=chk)
    if n % 100 == 0:
        print(n, len(res), round(time.time() - t0), flush=True)
pickle.dump(dict(res=res, skipped=skipped), open(OUT / "r2_frames.pkl", "wb"))
print("done", len(res), "videos with pairs;", len(skipped), "skipped", skipped[:10], round(time.time() - t0), "s")
